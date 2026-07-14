# Prediction interface for Cog ⚙️
# https://github.com/replicate/cog/blob/main/docs/python.md
# Inpaint uses ProPaint, run git clone https://github.com/sczhou/ProPainter.git beforehand
import sys
from typing import Optional
import os
import shutil
import imageio
import tempfile
from subprocess import call
from transformers import SamModel, SamProcessor

from omegaconf import open_dict
from hydra import compose, initialize
import cv2
import torch
import numpy as np
from PIL import Image
from typing import Optional
from cog import BasePredictor, Input, Path, BaseModel

from cutie.model.cutie import CUTIE
from cutie.inference.inference_core import InferenceCore
from cutie.inference.utils.args_utils import get_dataset_cfg
from gui.interactive_utils import (
    image_to_torch,
    torch_prob_to_numpy_mask,
    index_numpy_to_one_hot_torch,
    overlay_davis,
    color_map_np,
)


class ModelOutput(BaseModel):
    masked_out: Path
    inpaint_out: Optional[Path]
    first_mask_with_SAM: Optional[Path]
    overlay_out: Optional[Path]


class Predictor(BasePredictor):
    def setup(self) -> None:
        """Load the model into memory to make running multiple predictions efficient"""
        with torch.inference_mode():
            initialize(
                version_base="1.3.2", config_path="cutie/config", job_name="eval_config"
            )
            cfg = compose(config_name="eval_config")
            _ = get_dataset_cfg(cfg)
            with open_dict(cfg):
                cfg["weights"] = "/weights/cutie-base-mega.pth"
            # Load the network weights
            cutie = CUTIE(cfg).cuda().eval()
            model_weights = torch.load(cfg.weights)
            cutie.load_weights(model_weights)
            self.processor = InferenceCore(cutie, cfg=cfg)

        # segment-anything
        cache_dir = "/weights/sam"
        # sam_name = "facebook/sam-vit-huge" <- Não precisa mais do nome da nuvem
        
        print(">>> CARREGANDO PROCESSADOR SAM...", file=sys.stderr)
        self.sam_processor = SamProcessor.from_pretrained(
            cache_dir, local_files_only=True
        )
        print(">>> CARREGANDO MODELO SAM...", file=sys.stderr)
        self.sam_model = SamModel.from_pretrained(
            cache_dir, local_files_only=True
        ).to("cuda")
        self.sam_model.eval()

    def predict(
        self,
        video: Path = Input(description="Input video"),
        mask: Path = Input(
            description="Provide the mask for the first frame. "
            "You can leave this blank and use SAM to generate the mask below.",
            default=None,
        ),
        mask_with_SAM: Optional[str] = Input(
            description="Use SAM to generate mask, ignored if a mask_file is provided above. "
            "Provide coordinates of the object of interest in the format of `x | y`.",
            default=None,
        ),
        max_frames: Optional[int] = Input(
            description="Number of frames to process. Leave this blank to process the entire video.",
            default=None,
        ),
        inpaint_with_propainter: bool = Input(
            description="Remove the masked objects (inpaint) with ProPainter.",
            default=False,
        ),
        show_overlay_video: bool = Input(
            description="Output the video that overlays the mask on each frame. ",
            default=False,
        ),
    ) -> ModelOutput:
        """Run a single prediction on the model"""
        device = "cuda"
        torch.cuda.empty_cache()
        self.processor.clear_memory()

        coord = None
        if mask is None:
            # generate mask for the first frame with SAM
            sam_out = Path(tempfile.mkdtemp()) / "sam_mask.png"
            assert (
                mask_with_SAM is not None
            ), "Please provide a mask file the coordinate of the object to generate the mask with SAM."
            try:
                coord = [float(coord.strip()) for coord in mask_with_SAM.split("|")]
                print(f"Will use SAM to segment object at {coord}.")
            except (IndexError, ValueError):
                raise ValueError(
                    "Could not extract valid x, y values from the mask_with_SAM."
                )
        else:
            sam_out = None
            mask = np.array(Image.open(str(mask)))
            print(f"Masks detected in provided mask: {np.unique(mask)}")
            # if there are 2 values in mask we cast it to boolean, otherwise index_numpy_to_one_hot_torch fails later
            if len(np.unique(mask)) == 2:
                mask = mask == max(np.unique(mask))
            num_objects = len(np.unique(mask)) - 1
            assert num_objects > 0, "No object detected, please provide a valid mask."

        # read the input video
        cap = cv2.VideoCapture(str(video))
        frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
        current_frame_index = 0
        num_digits = 6
        overlay_image_list, masks_image_list = [], []

        # Diretórios Originais (1080p) e Proxies (480p) para resolver o OOM
        base_tmp = tempfile.mkdtemp()
        out_mask_dir = f"{base_tmp}/out_mask_dir"
        frames_dir = f"{base_tmp}/frames_dir"
        masks_480p_dir = f"{base_tmp}/masks_480p_dir"
        frames_480p_dir = f"{base_tmp}/frames_480p_dir"
        inpaint_out_dir = f"{base_tmp}/inpaint_out_dir"
        
        for img_dir in [out_mask_dir, frames_dir, masks_480p_dir, frames_480p_dir, inpaint_out_dir]:
            os.makedirs(img_dir, exist_ok=True)

        with torch.inference_mode():
            with torch.cuda.amp.autocast(enabled=True):
                while cap.isOpened():
                    # load frame-by-frame
                    _, frame = cap.read()
                    if frame is None or (
                        max_frames is not None and current_frame_index >= max_frames
                    ):
                        break

                    if current_frame_index == 0 and coord is not None:
                        # generate mask for the first frame with SAM
                        inputs = self.sam_processor(
                            frame, input_points=[[coord]], return_tensors="pt"
                        ).to("cuda")
                        outputs = self.sam_model(**inputs)
                        masks = self.sam_processor.image_processor.post_process_masks(
                            outputs.pred_masks,
                            inputs["original_sizes"],
                            inputs["reshaped_input_sizes"],
                        )
                        mask = masks[0].detach().cpu().numpy()[0, 0]
                        Image.fromarray(mask).save(str(sam_out))

                        num_objects = len(np.unique(mask)) - 1
                        print(f"Mask detected by SAM with {num_objects} objects")
                        assert (
                            num_objects > 0
                        ), "No object detected, please provide valid coordinates."

                    # convert numpy array to pytorch tensor format
                    frame_torch = image_to_torch(frame, device=device)
                    if current_frame_index == 0:
                        mask_torch = index_numpy_to_one_hot_torch(
                            mask, num_objects + 1
                        ).to(device)
                        prediction = self.processor.step(
                            frame_torch, mask_torch[1:], idx_mask=False
                        )
                    else:
                        prediction = self.processor.step(frame_torch)

                    # argmax, convert to numpy
                    prediction = torch_prob_to_numpy_mask(prediction)
                    mask_out = color_map_np[prediction]
                    masks_image_list.append(mask_out)
                    
                    if show_overlay_video:
                        visualization = overlay_davis(frame, prediction)
                        overlay_image_list.append(visualization)

                    padded_idx = str(current_frame_index).zfill(num_digits)
                    
                    # 1. Salva Frames e Máscaras Originais (1080p)
                    Image.fromarray(mask_out).save(f"{out_mask_dir}/mask_{padded_idx}.png")
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    Image.fromarray(frame_rgb).save(f"{frames_dir}/frame_{padded_idx}.png")

                    # 2. Faz o Downscale Inteligente para 480p (Para evitar CUDA OOM no ProPainter)
                    h, w = frame.shape[:2]
                    scale = 480.0 / min(h, w) # Reduz baseando-se no lado menor
                    if scale < 1.0:
                        new_w, new_h = int(w * scale), int(h * scale)
                        # Garante que as dimensões sejam números pares (exigência de codecs e modelos)
                        new_w -= new_w % 2
                        new_h -= new_h % 2
                    else:
                        new_w, new_h = w, h

                    frame_480p = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    mask_480p = cv2.resize(mask_out, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                    frame_480p_rgb = cv2.cvtColor(frame_480p, cv2.COLOR_BGR2RGB)

                    Image.fromarray(frame_480p_rgb).save(f"{frames_480p_dir}/frame_{padded_idx}.png")
                    Image.fromarray(mask_480p).save(f"{masks_480p_dir}/mask_{padded_idx}.png")

                    current_frame_index += 1

        masked_out = Path("/tmp/masked_out_final.mp4")
        overlay_out = Path("/tmp/overlay_out_final.mp4")

        writer = imageio.get_writer(str(masked_out), format="FFMPEG", fps=frame_rate)
        for f in masks_image_list:
            writer.append_data(f)
        writer.close()

        if inpaint_with_propainter:
            inpaint_out = Path("/tmp/inpaint_out_final.mp4")

            # Limpa VRAM antes do ProPainter
            torch.cuda.empty_cache() 

            # Roda o ProPainter usando a pasta leve de 480p
            command = (
                "python ProPainter/inference_propainter.py --video "
                + frames_480p_dir
                + " --mask "
                + masks_480p_dir
                + " --output "
                + inpaint_out_dir
            )
            print("Executando ProPainter no modo Proxy 480p...")
            import subprocess
            try:
                # Se o ProPainter travar, ele vai parar aqui e capturar o erro
                subprocess.run(command, shell=True, check=True, capture_output=True, text=True, encoding='utf-8')
            except subprocess.CalledProcessError as e:
                # Mostra o log real da falha (OOM, erro de pacote, etc)
                raise RuntimeError(f"O ProPainter CRASHOOU!\nLOG DE ERRO: {e.stderr}\nSAÍDA: {e.stdout}")
            
            # Como a pasta agora é absoluta, pegamos o nome correto da subpasta gerada
            nome_pasta_input = os.path.basename(frames_480p_dir)
            ai_video_path = f"{inpaint_out_dir}/{nome_pasta_input}/inpaint_out.mp4"
            
            print("ProPainter finalizado. Iniciando Upscale e Composição Alpha (1080p)...", file=sys.stderr)

            if not os.path.exists(ai_video_path):
                raise RuntimeError(f"Erro Crítico: O ProPainter diz que terminou, mas o arquivo não está em: {ai_video_path}")
            # 3. Composição (Blend) - Traz de volta para a resolução Original
            writer_final = imageio.get_writer(str(inpaint_out), format="FFMPEG", fps=frame_rate)
            cap_ai = cv2.VideoCapture(ai_video_path)
            frame_idx = 0

            while True:
                ret, ai_frame_bgr = cap_ai.read()
                if not ret:
                    break

                padded_idx = str(frame_idx).zfill(num_digits)
                orig_frame_path = f"{frames_dir}/frame_{padded_idx}.png"
                orig_mask_path = f"{out_mask_dir}/mask_{padded_idx}.png"

                if not os.path.exists(orig_frame_path):
                    break

                orig_frame = cv2.imread(orig_frame_path)
                orig_mask = cv2.imread(orig_mask_path, cv2.IMREAD_GRAYSCALE)

                h, w = orig_frame.shape[:2]

                # Upscale do Frame da IA para o tamanho original
                ai_frame = cv2.resize(ai_frame_bgr, (w, h), interpolation=cv2.INTER_CUBIC)

                # Transforma a máscara em valores binários (1.0 para a área alterada, 0.0 para o fundo)
                mask_normalized = (orig_mask > 0).astype(float)
                mask_3d = np.expand_dims(mask_normalized, axis=-1)

                # Matemática da fusão: IA nas áreas brancas da máscara, Vídeo Original no resto.
                final_frame = (ai_frame * mask_3d) + (orig_frame * (1.0 - mask_3d))
                final_frame = np.clip(final_frame, 0, 255).astype(np.uint8)

                # Volta para RGB e salva no vídeo final
                final_frame_rgb = cv2.cvtColor(final_frame, cv2.COLOR_BGR2RGB)
                writer_final.append_data(final_frame_rgb)
                
                frame_idx += 1

            cap_ai.release()
            writer_final.close()

            if show_overlay_video:
                shutil.copy(
                    f"{inpaint_out_dir}/{frames_480p_dir}/masked_in.mp4", str(overlay_out)
                )

            print("Pipeline finalizado com sucesso!")

            return ModelOutput(
                masked_out=masked_out,
                overlay_out=overlay_out if show_overlay_video else None,
                first_mask_with_SAM=sam_out if sam_out is not None else None,
                inpaint_out=inpaint_out,
            )

        if show_overlay_video:
            writer = imageio.get_writer(overlay_out, format="FFMPEG", fps=frame_rate)
            for f in overlay_image_list:
                writer.append_data(f)
            writer.close()

        return ModelOutput(
            masked_out=masked_out,
            overlay_out=overlay_out if show_overlay_video else None,
            first_mask_with_SAM=sam_out if sam_out is not None else None,
        )