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
from .test_provider_base import *
from .thinking import *
from .web_search import *
from .models import *
from .mcp import *
from .test_mcp_connection import *
from .tool_support_provider import *
from .config_provider import *
from .test_config_routing import *
from .test_gemini import *
from .test_gemini_speech import *
from .test_registry import *
from .test_duckduckgo_solver import *
from .test_install_extras import *
from .test_chatgpt import *
from .test_openai_token_images import *
from .test_openaichat_system_truncation import *
# from .test_qwen_stream import *
from .test_qwen_auth import *
from .test_qwen_guest import *
from .test_deepseek_chunk_log import *
from .test_deepseek_stream import *
from .test_deepseek_upload import *
from .test_deepseek_explicit_auth import *
from .test_auth_retry import *
from .test_api_route import *
from .test_client_disconnect import *
from .test_ainestra_cloud import *
from .test_issue_3547_providers import *
from .test_muse_provider import *
from .test_models_cache import *
from .test_find_stop import *
from .test_request_path import *
try:
    from .test_tool_emulation import *
except ImportError:
    pass
from .test_cookie_files import *
from .test_last_message import *
from .test_retry_after import *
from .test_cache_tools_opencode import *
from .test_browser_lifetime import *
from .test_provider_login import *
from .test_login_lock import *
from .test_explicit_auth_siblings import *
from .test_github_copilot_responses import *
from .test_local_llamacpp import *
from .test_cli_cmd import *
from .test_cli_agent import *
from .test_hoerspiel import *
from .test_apply_patch import *
from .test_office_files import *
from .test_file_tools import *
from .test_mcp_file_tools import *
from .test_harness_opencode import *
try:
    from .test_api_auth import *
except ImportError:
    pass
try:
    from .test_api_error_shape import *
except ImportError:
    pass
try:
    from .test_api_media import *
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
from .test_provider_health import *
from .test_observability import *
from .test_sandbox_executor import *
try:
    from .test_harness_protocols import *
except ImportError:
    pass
from .test_harness_fixes import *
from .test_lightpanda import *
from .test_browser_window import *
from .test_har import *
from .test_langfuse_tracing import *
from .test_google_search import *
from .test_browsing import TestSpecStream, TestSearchApi
from .test_create_images_provider import *
from .test_web_search_skip import *
from .test_locals_provider import *
from .test_authed_provider import *
from .test_provider_fixes import *
from .test_provider_models_refresh import *
from .test_dead_model_aliases import *
from .test_strict_api import *
from .test_strict_browsing import *
from .test_strict_core import *
from .test_strict_gemini import *
from .test_strict_misc_providers import *
from .test_provider_loader import *
from .test_providers_cache import *
from .test_huggingface_media import *

# Registered by the excluded-test triage (2026-12-16): these files passed
# locally but were never collected by CI.
from .test_anondrop import *
from .test_antigravity_accounts import *
from .test_antigravity_tools import *
from .test_cdp_parallel import *
from .test_cdp_webview_container import *
from .test_client_factory import *
from .test_lazy_imports import *
from .test_desktop_install import *
from .test_discord_bot import *
from .test_files import *
from .test_media_and_search import *
from .test_install_sh import *
from .test_minimax import *
from .test_optimize_request import *
from .test_pi_freeflow import *
from .test_pollinations_credentials import *
from .test_provider_asyncio import *
from .test_qwen_stream import *
from .test_reasoning_standardization import *
from .test_request_tracking import *
from .test_run_tools_names import *
from .test_sandbox_cli_bin_catalog import *
from .test_sandbox_cli_commands import *
from .test_sandbox_cli_management import *
from .test_sandbox_cli_opencode_tools import *
from .test_sandbox_cli_path import *
from .test_sandbox_cli_urls import *
from .test_sandbox_desktop_controls import *
from .test_sandbox_images import *
from .test_sandbox_menu import *
from .test_sandbox_settings import *
try:
    from .test_tool_loop_detection import *
except ImportError:
    pass
from .test_terminal_and_gateway import *
from .test_tool_support_enhanced import *
from .test_cache_control_models_refresh import *
try:
    from .test_api_quota import *
except ImportError:
    pass
try:
    from .test_cli import *
except ImportError:
    pass
try:
    from .test_log_fixes import *
except ImportError:
    pass
try:
    from .test_pass_hop import *
except ImportError:
    pass

from .test_android_container_catalog import *
from .test_android_models import *
from .test_example_models import *
from .test_diff_docs import *
from .test_sandbox_cli_nodejs import *
try:
    from .test_gui_performance import *
except ImportError:
    pass
try:
    from .test_gui_backend import *
except ImportError:
    pass
try:
    from .test_gui_version import *
except ImportError:
    pass
try:
    from .test_model_tags import *
except ImportError:
    pass
# test_qwen_auth and test_models_cache were registered by the
# overnight/fixes-2026-12-15 and openai-template-models-cache branches.
from .test_env_docs_drift import *
try:
    from .test_native_status import *
except ImportError:
    pass

# Security regression tests that existed but were never collected by
# CI (#3653 secret binding, #3654 /api/logs, HAR log guard), plus the
# guard that fails when a test_*.py file is missing from this list.
# test_secret_user_binding skips its cryptography/fastapi tests when
# those optional dependencies are absent (minimum-requirements job).
from .test_ci_collection import *
from .test_media_provider import *
from .test_cli_tool import *
from .test_markitdown_lite import *
try:
    # Imports fastapi at module level; absent in the minimum-requirements
    # (Python 3.10) job, like test_api_auth above.
    from .test_litellm_proxy import *
except ImportError:
    pass
from .test_conversation_export import *
from .test_prompt_templates import *
from .test_doctor import *
from .test_har_log_guard import *
from .test_secret_user_binding import *
try:
    from .test_api_logs_security import *
except ImportError:
    pass

unittest.main()
