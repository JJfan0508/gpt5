import os
import io
import base64
from typing import Tuple

import numpy as np
from PIL import Image

try:
	from openai import OpenAI
except Exception:  # pragma: no cover
	OpenAI = None  # type: ignore

try:
	import torch
except Exception:  # pragma: no cover
	torch = None  # type: ignore


class OpenAIChatWithImage:
	CATEGORY = "AI/OpenAI"
	RETURN_TYPES = ("STRING",)
	RETURN_NAMES = ("text",)
	FUNCTION = "run"
	OUTPUT_NODE = True

	@classmethod
	def INPUT_TYPES(cls):
		return {
			"required": {
				"system_prompt": ("STRING", {"multiline": True, "default": "You are a helpful assistant that analyzes images."}),
				"user_prompt": ("STRING", {"multiline": True, "default": "Please describe this image in detail."}),
				"image": ("IMAGE",),
				"model_name": ("STRING", {"multiline": False, "default": "gpt-4o-mini"}),
				"api_key": ("STRING", {"multiline": False, "default": ""}),
			},
		}

	@staticmethod
	def _image_tensor_to_base64_png(image_tensor) -> str:
		# Accept torch.Tensor or numpy.ndarray; expect shape [B, H, W, C] with values in [0, 1]
		arr = image_tensor
		if torch is not None and isinstance(image_tensor, torch.Tensor):
			arr = image_tensor.detach().cpu().numpy()
		elif not isinstance(image_tensor, np.ndarray):
			raise ValueError(f"Unsupported image type: {type(image_tensor)} (expected torch.Tensor or numpy.ndarray)")

		if arr.ndim != 4 or arr.shape[-1] not in (1, 3, 4):
			raise ValueError(f"Unexpected image tensor shape: {arr.shape}")
		# Use first image in batch
		img = arr[0]
		if img.dtype != np.uint8:
			img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
		if img.shape[-1] == 1:
			img = np.repeat(img, 3, axis=-1)
		pil_img = Image.fromarray(img)
		buf = io.BytesIO()
		pil_img.save(buf, format="PNG")
		b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
		return f"data:image/png;base64,{b64}"

	def run(self, system_prompt: str, user_prompt: str, image, model_name: str, api_key: str) -> Tuple[str]:
		if OpenAI is None:
			msg = "Error: openai package not available. Please install 'openai' >= 1.0 and try again."
			return {"result": (msg,), "ui": {"text": (msg,)}}

		# 优先使用节点输入的API key，如果为空则使用环境变量
		key = api_key.strip() if api_key.strip() else os.environ.get("OPENAI_API_KEY", "")
		if not key:
			msg = "Error: OPENAI_API_KEY not set. Please provide API key in the node input or set as environment variable."
			return {"result": (msg,), "ui": {"text": (msg,)}}

		# 检查模型名称是否输入
		if not model_name.strip():
			msg = "Error: Model name is required. Please enter a valid OpenAI model name (e.g., gpt-4o-mini, gpt-4o, gpt-4-turbo)."
			return {"result": (msg,), "ui": {"text": (msg,)}}

		try:
			data_url = self._image_tensor_to_base64_png(image)
		except Exception as e:
			msg = f"Error converting image: {e}"
			return {"result": (msg,), "ui": {"text": (msg,)}}

		try:
			client = OpenAI(api_key=key)

			# Build messages for OpenAI Chat Completions API
			messages = []
			
			# Add system message if provided
			if system_prompt.strip():
				messages.append({
					"role": "system",
					"content": system_prompt.strip()
				})

			# Build user message content
			user_content = []
			if user_prompt.strip():
				user_content.append({
					"type": "text",
					"text": user_prompt.strip()
				})
			
			user_content.append({
				"type": "image_url",
				"image_url": {
					"url": data_url
				}
			})

			messages.append({
				"role": "user",
				"content": user_content
			})

			# Make API call using the user-specified model
			response = client.chat.completions.create(
				model=model_name.strip(),
				messages=messages,
				max_tokens=1000
			)

			# Extract text from response
			text = response.choices[0].message.content
			
			if not text:
				text = "No response received from OpenAI API."

			return {"result": (text,), "ui": {"text": (text,)}}
		except Exception as e:
			msg = f"OpenAI API error: {e}"
			return {"result": (msg,), "ui": {"text": (msg,)}}


NODE_CLASS_MAPPINGS = {
	"OpenAIChatWithImage": OpenAIChatWithImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
	"OpenAIChatWithImage": "OpenAI Chat (Manual Input)",
}
