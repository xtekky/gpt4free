from typing import Any, Dict, Optional, Union


class ErrorDataDict(Dict[str, Any]):
    pass


class QwenCredentials(Dict[str, Any]):
    pass


class IQwenOAuth2Client:
    def setCredentials(self, credentials: QwenCredentials) -> None:
        raise NotImplementedError

    def getCredentials(self) -> QwenCredentials:
        raise NotImplementedError

    async def getAccessToken(self) -> Dict[str, Optional[str]]:
        raise NotImplementedError

    async def requestDeviceAuthorization(
        self, options: dict[str, Any]
    ) -> Union[Dict[str, Any], ErrorDataDict]:
        raise NotImplementedError

    async def pollDeviceToken(self, options: dict[str, Any]) -> Union[Dict[str, Any], ErrorDataDict]:
        raise NotImplementedError

    async def refreshAccessToken(self) -> Union[Dict[str, Any], ErrorDataDict]:
        raise NotImplementedError
