import unittest

import g4f.debug

g4f.debug.version_check = False

from .test_asyncio_completion import *
from .backend import *
from .main import *
from .model import *
from .client import *
from .image_client import *
from .include import *
from .retry_provider import *
from .thinking import *
from .web_search import *
from .models import *
from .mcp import *
from .tool_support_provider import *
from .config_provider import *
from .test_gemini import *
from .test_registry import *
from .test_duckduckgo_solver import *
from .test_chatgpt import *
from .test_openai_token_images import *
# from .test_qwen_stream import *
# from .test_qwen_auth import *
# from .test_qwen_guest import *
from .test_deepseek_chunk_log import *
# from .test_deepseek_stream import *
from .test_deepseek_upload import *
from .test_auth_retry import *
from .test_api_route import *
from .test_find_stop import *
from .test_retry_after import *
from .test_cache_tools_opencode import *
from .test_browser_lifetime import *
from .test_provider_login import *
from .test_explicit_auth_siblings import *
from .test_github_copilot_responses import *
from .test_local_llamacpp import *
from .test_harness_opencode import *
try:
    from .test_api_auth import *
except ImportError:
    pass
try:
    from .test_api_cors import *
except ImportError:
    pass
try:
    from .test_backend_ws import *
except ImportError:
    pass
try:
    from .test_domain_router import *
except ImportError:
    pass
try:
    from .test_sandbox_apps import *
except ImportError:
    pass
from .test_provider_routing import *
try:
    from .test_harness_protocols import *
except ImportError:
    pass
from .test_harness_fixes import *
from .test_lightpanda import *
from .test_har import *
from .test_langfuse_tracing import *
from .test_google_search import *
from .test_browsing import TestSpecStream
from .test_create_images_provider import *
from .test_web_search_skip import *
from .test_locals_provider import *
from .test_authed_provider import *
from .test_provider_fixes import *
from .test_strict_api import *
from .test_strict_browsing import *
from .test_strict_core import *
from .test_strict_gemini import *
from .test_strict_misc_providers import *
# from .test_cdp_parallel import *

unittest.main()
