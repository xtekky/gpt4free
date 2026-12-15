from __future__ import annotations

import base64
import json
import os
import re
import time
import uuid
import random
from urllib.parse import unquote
from copy import deepcopy
from typing import Any, Optional

try:
    from .crypt import decrypt, encrypt
except ImportError:
    pass
from ...requests import StreamSession
from ...cookies import get_cookies_dir
from ...errors import NoValidHarFileError
from ...har import strip_har_binary
from ... import debug

arkose_url = "https://tcr9i.chat.openai.com/fc/gt2/public_key/35536E1E-65B4-4D96-9D97-6ADB7EFF8147"
backend_url = "https://chatgpt.com/backend-api/f/conversation"
prepare_url = "https://chatgpt.com/backend-api/f/conversation/prepare"
backend_anon_url = "https://chatgpt.com/backend-anon/f/conversation"
start_url = "https://chatgpt.com/"
conversation_url = "https://chatgpt.com/c/"


class RequestConfig:
    cookies: Optional[dict[str, Any]] = None
    headers: Optional[dict[str, Any]] = None
    access_token: Optional[str] = None
    proof_token: Optional[list[Any]] = None
    turnstile_token: Optional[str] = None
    arkose_request: Optional[arkReq] = None
    arkose_token: Optional[str] = None
    data_build: str = "prod-329d9af90bc80a50b17d4b6f95c261f7c70f5a9b"


class arkReq:
    def __init__(
        self, arkURL: str, arkBx: str, arkHeader: dict[str, Any], arkBody: dict[str, Any],
        arkCookies: dict[str, Any], userAgent: str,
    ) -> None:
        self.arkURL = arkURL
        self.arkBx = arkBx
        self.arkHeader = arkHeader
        self.arkBody = arkBody
        self.arkCookies = arkCookies
        self.userAgent = userAgent


def get_har_files() -> list[str]:
    if not os.access(get_cookies_dir(), os.R_OK):
        raise NoValidHarFileError("har_and_cookies dir is not readable")
    harPath = []
    for root, _, files in os.walk(get_cookies_dir()):
        for file in files:
            if file.endswith(".har"):
                harPath.append(os.path.join(root, file))
        break
    if not harPath:
        raise NoValidHarFileError("No .har file found")
    harPath.sort(key=lambda x: os.path.getmtime(x))
    return harPath


def readHAR(request_config: RequestConfig) -> None:
    for path in get_har_files():
        with open(path, "rb") as file:
            try:
                harFile = json.loads(file.read())
            except json.JSONDecodeError:
                # Error: not a HAR file!
                continue
            strip_har_binary(harFile)
            for v in harFile["log"]["entries"]:
                v_headers = get_headers(v)
                if arkose_url == v["request"]["url"]:
                    request_config.arkose_request = parseHAREntry(v)
                elif v["request"]["url"].startswith(start_url):
                    try:
                        match = re.search(
                            r'"accessToken":"(.*?)"', v["response"]["content"]["text"]
                        )
                        if match:
                            request_config.access_token = match.group(1)
                    except KeyError:
                        pass
                    try:
                        if "openai-sentinel-proof-token" in v_headers:
                            request_config.headers = v_headers
                            request_config.proof_token = json.loads(
                                base64.b64decode(
                                    v_headers["openai-sentinel-proof-token"]
                                    .split("gAAAAAB", 1)[-1]
                                    .encode()
                                ).decode()
                            )
                        if "openai-sentinel-turnstile-token" in v_headers:
                            request_config.turnstile_token = v_headers[
                                "openai-sentinel-turnstile-token"
                            ]
                        if "authorization" in v_headers:
                            request_config.access_token = v_headers[
                                "authorization"
                            ].split(" ")[1]
                        request_config.cookies = {
                            c["name"]: c["value"] for c in v["request"]["cookies"]
                        }
                    except Exception as e:
                        debug.log(f"Error on read headers: {e}")


def get_headers(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        h["name"].lower(): h["value"]
        for h in entry["request"]["headers"]
        if h["name"].lower() not in ["content-length", "cookie"]
        and not h["name"].startswith(":")
    }


def parseHAREntry(entry: dict[str, Any]) -> arkReq:
    tmpArk = arkReq(
        arkURL=entry["request"]["url"],
        arkBx="",
        arkHeader=get_headers(entry),
        arkBody={
            p["name"]: unquote(p["value"])
            for p in entry["request"]["postData"]["params"]
            if p["name"] not in ["rnd"]
        },
        arkCookies={c["name"]: c["value"] for c in entry["request"]["cookies"]},
        userAgent="",
    )
    tmpArk.userAgent = str(tmpArk.arkHeader.get("user-agent", ""))
    bda = tmpArk.arkBody["bda"]
    bw = tmpArk.arkHeader["x-ark-esync-value"]
    tmpArk.arkBx = decrypt(bda, tmpArk.userAgent + bw) or ""
    return tmpArk


def genArkReq(chatArk: arkReq) -> arkReq:
    tmpArk: arkReq = deepcopy(chatArk)
    if tmpArk is None or not tmpArk.arkBody or not tmpArk.arkHeader:
        raise RuntimeError("The .har file is not valid")
    bda, bw = getBDA(tmpArk)

    tmpArk.arkBody["bda"] = base64.b64encode(bda.encode()).decode()
    tmpArk.arkBody["rnd"] = str(random.random())
    tmpArk.arkHeader["x-ark-esync-value"] = bw
    return tmpArk


async def sendRequest(tmpArk: arkReq, proxy: Optional[str] = None) -> str:
    async with StreamSession(
        headers=tmpArk.arkHeader, cookies=tmpArk.arkCookies, proxies={"https": proxy}
    ) as session:
        async with session.post(tmpArk.arkURL, data=tmpArk.arkBody) as response:
            data = await response.json()
            arkose = data.get("token")
    if not isinstance(arkose, str) or "sup=1|rid=" not in arkose:
        raise RuntimeError("No valid arkose token generated")
    return arkose


def getBDA(arkReq: arkReq) -> tuple[str, str]:
    bx = arkReq.arkBx

    bx = re.sub(r'"key":"n","value":"\S*?"', f'"key":"n","value":"{getN()}"', bx)
    oldUUID_search = re.search(r'"key":"4b4b269e68","value":"(\S*?)"', bx)
    if oldUUID_search:
        oldUUID = oldUUID_search.group(1)
        newUUID = str(uuid.uuid4())
        bx = bx.replace(oldUUID, newUUID)

    bw = getBw(getBt())
    encrypted_bx = encrypt(bx, arkReq.userAgent + bw)
    return encrypted_bx, bw


def getBt() -> int:
    return int(time.time())


def getBw(bt: int) -> str:
    return str(bt - (bt % 21600))


def getN() -> str:
    timestamp = str(int(time.time()))
    return base64.b64encode(timestamp.encode()).decode()


async def get_request_config(
    request_config: RequestConfig, proxy: str
) -> RequestConfig:
    readHAR(request_config)
    if request_config.arkose_request is not None:
        request_config.arkose_token = await sendRequest(
            genArkReq(request_config.arkose_request), proxy
        )
    if request_config.proof_token is None:
        raise NoValidHarFileError("No proof_token found in .har files")
    return request_config
