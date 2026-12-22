from __future__ import annotations

import os, requests, time, json
from ...typing import CreateResult, Messages, ImageType
from ..base_provider import AbstractProvider
from ...cookies import get_cookies
from ...image import to_bytes
from typing import Any, Optional


class Reka(AbstractProvider):
    domain = "space.reka.ai"
    url = f"https://{domain}"
    working = False
    needs_auth = True
    supports_stream = True
    default_vision_model = "reka"
    cookies: dict[str, str] = {}
    proxy: Optional[str] = None

    @classmethod
    def _proxies(cls) -> Optional[dict[str, str]]:
        # requests expects a dict; passing the bare proxy string breaks it.
        return {"http": cls.proxy, "https": cls.proxy} if cls.proxy else None

    @classmethod
    def create_completion(
        cls,
        model: str,
        messages: Messages,
        stream: bool = True,
        proxy: Optional[str] = None,
        api_key: Optional[str] = None,
        image: Optional[ImageType] = None,
        **kwargs: Any,
    ) -> CreateResult:
        cls.proxy = proxy

        if not api_key:
            cls.cookies = get_cookies(cls.domain, cache_result=False)
            if not cls.cookies:
                raise ValueError(f"No cookies found for {cls.domain}")
            elif "appSession" not in cls.cookies:
                raise ValueError(
                    f"No appSession found in cookies for {cls.domain}, log in or provide bearer_auth"
                )
            api_key = cls.get_access_token()

        conversation = []
        for message in messages:
            conversation.append(
                {
                    "type": "human",
                    "text": message["content"],
                }
            )

        if image:
            image_url = cls.upload_image(api_key, image)
            conversation[-1]["image_url"] = image_url
            conversation[-1]["media_type"] = "image"

        headers = {
            "accept": "*/*",
            "accept-language": "en,fr-FR;q=0.9,fr;q=0.8,es-ES;q=0.7,es;q=0.6,en-US;q=0.5,am;q=0.4,de;q=0.3",
            "authorization": f"Bearer {api_key}",
            "content-type": "application/json",
            "origin": cls.url,
            "priority": "u=1, i",
            "sec-ch-ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"macOS"',
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        }

        json_data: dict[str, Any] = {
            "conversation_history": conversation,
            "stream": True,
            "use_search_engine": False,
            "use_code_interpreter": False,
            "model_name": "reka-core",
            "random_seed": int(time.time() * 1000),
        }

        tokens = ""

        response = requests.post(
            f"{cls.url}/api/chat",
            cookies=cls.cookies,
            headers=headers,
            json=json_data,
            proxies=cls._proxies(),
            stream=True,
        )

        for completion in response.iter_lines():
            if b"data" in completion:
                token_data = json.loads(completion.decode("utf-8")[5:])["text"]

                yield (token_data.replace(tokens, ""))

                tokens = token_data

    @classmethod
    def upload_image(cls, access_token: str, image: ImageType) -> str:
        boundary_token = os.urandom(8).hex()

        headers = {
            "accept": "*/*",
            "accept-language": "en,fr-FR;q=0.9,fr;q=0.8,es-ES;q=0.7,es;q=0.6,en-US;q=0.5,am;q=0.4,de;q=0.3",
            "authorization": f"Bearer {access_token}",
            "content-type": f"multipart/form-data; boundary=----WebKitFormBoundary{boundary_token}",
            "origin": cls.url,
            "priority": "u=1, i",
            "referer": f"{cls.url}/chat/hPReZExtDOPvUfF8vCPC",
            "sec-ch-ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"macOS"',
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        }

        image_data = to_bytes(image)

        boundary = f"----WebKitFormBoundary{boundary_token}"
        data = f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="image.png"\r\nContent-Type: image/png\r\n\r\n'
        data += image_data.decode("latin-1")
        data += f"\r\n--{boundary}--\r\n"

        response = requests.post(
            f"{cls.url}/api/upload-image",
            cookies=cls.cookies,
            headers=headers,
            proxies=cls._proxies(),
            data=data.encode("latin-1"),
        )

        return str(response.json()["media_url"])

    @classmethod
    def get_access_token(cls) -> str:
        headers = {
            "accept": "*/*",
            "accept-language": "en,fr-FR;q=0.9,fr;q=0.8,es-ES;q=0.7,es;q=0.6,en-US;q=0.5,am;q=0.4,de;q=0.3",
            "priority": "u=1, i",
            "referer": f"{cls.url}/chat",
            "sec-ch-ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"macOS"',
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        }

        try:
            response = requests.get(
                f"{cls.url}/bff/auth/access_token",
                cookies=cls.cookies,
                headers=headers,
                proxies=cls._proxies(),
            )

            return str(response.json()["accessToken"])

        except Exception as e:
            raise ValueError(
                f"Failed to get access token: {e}, refresh your cookies / log in into {cls.domain}"
            )
