from typing import Any, Dict, Optional, Union


class ErrorDataDict(Dict[str, Any]):
    pass


class GithubCredentials(Dict[str, Any]):
    pass


class IGithubOAuth2Client:
    def setCredentials(self, credentials: GithubCredentials) -> None:
        raise NotImplementedError

    def getCredentials(self) -> GithubCredentials:
        raise NotImplementedError

    async def getAccessToken(self) -> Dict[str, Optional[str]]:
        raise NotImplementedError

    async def requestDeviceAuthorization(
        self, options: dict[str, Any]
    ) -> Union[Dict[str, Any], ErrorDataDict]:
        raise NotImplementedError

    async def pollDeviceToken(self, options: dict[str, Any]) -> Union[Dict[str, Any], ErrorDataDict]:
        raise NotImplementedError
