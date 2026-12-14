import os

from setuptools import find_packages, setup

current_dir = os.path.abspath(os.path.dirname(__file__))

with open(os.path.join(current_dir, "README.md"), "r", encoding="utf-8") as f:
    long_description = f.read()

long_description = long_description.replace("[!NOTE]", "")

requirements_files = {
    "requirements.txt": "all",
    "requirements-min.txt": "min",
}

# The "slim" extra (g4f-go and the slim Docker image install g4f[slim]).
# docker/Dockerfile-armv7 reads this list from setup.py.
SLIM_REQUIREMENTS = [
    "requests",
    "pycryptodome",
    "curl_cffi>=0.6.2",
    "aiohttp",
    "certifi",
    "nest-asyncio2",
    "werkzeug",
    "pillow",
    "fastapi",
    "uvicorn",
    "websockets",
    "flask[async]",
    "brotli",
    "beautifulsoup4",
    "aiohttp_socks",
    "cryptography",
    "python-multipart",
    "a2wsgi",
    "python-dotenv",
    "ddgs",
    "pystray",
]

requirements = {}
for file, key in requirements_files.items():
    with open(os.path.join(current_dir, file), "r", encoding="utf-8") as f:
        requirements[key] = [line.strip() for line in f if line.strip() and not line.startswith("#")]

with open(os.path.join(current_dir, "README.md"), "r", encoding="utf-8") as f:
    long_description = f.read()

EXTRA_REQUIRE = {
    **requirements,
    "slim": SLIM_REQUIREMENTS,
    "image": [
        "pillow",
        "cairosvg",
        "beautifulsoup4",
    ],
    "api": ["loguru", "fastapi", "uvicorn", "websockets", "python-multipart", "a2wsgi"],
    "gui": [
        "werkzeug",
        "flask[async]",
        "beautifulsoup4",
        "pillow",
    ],
    "search": [
        "beautifulsoup4",
        "pillow",
        "ddgs",
    ],
    "local": ["gpt4all"],
    "files": [
        "beautifulsoup4",
        "markitdown[all]",
    ],
    "tray": [
        "pystray",
        "pillow",
        "cairosvg",
        "python-xlib; sys_platform == 'linux'",
    ],
    "tracing": ["langfuse"],
    "wasmtime": [
        "wasmtime",
        "numpy",
    ],
}

DESCRIPTION = (
    "The official gpt4free repository | various collection of powerful language models"
)

# Setting up
setup(
    name="g4f",
    version=os.environ.get("G4F_VERSION"),
    author="Tekky",
    author_email="<support@g4f.ai>",
    description=DESCRIPTION,
    long_description_content_type="text/markdown",
    long_description=long_description,
    packages=find_packages(),
    package_data={"g4f": ["providers.json"]},
    include_package_data=True,
    install_requires=requirements["min"],
    extras_require=EXTRA_REQUIRE,
    entry_points={
        "console_scripts": [
            "g4f=g4f.cli:main",
            "g4f-mcp=g4f.mcp.server:main",
            "g4f-tray=g4f.tray:_tray_main",
            "anondrop=tools.anondrop:main",
        ],
    },
    url="https://github.com/xtekky/gpt4free",  # Link to your GitHub repository
    project_urls={
        "Source Code": "https://github.com/xtekky/gpt4free",  # GitHub link
        "Bug Tracker": "https://github.com/xtekky/gpt4free/issues",  # Link to issue tracker
    },
    keywords=[
        "gpt4free",
        "gpt4free.js",
        "g4f",
        "g4f.dev",
        "javascript",
        "npm",
        "browser",
        "gpt",
        "chatgpt",
        "deepseek",
        "openai",
        "ai",
        "client",
        "sdk",
        "free",
        "ai",
        "gpt-4",
        "gpt-4o",
        "chat",
        "api",
        "browser",
        "ai",
        "ai",
        "js",
        "client",
        "text",
        "generation",
        "image",
        "generation",
        "in-browser",
        "ai",
        "frontend",
        "ai",
        "openai",
        "alternative",
        "javascript",
        "ai",
        "library",
        "nodejs",
        "prompt",
        "engineering",
        "chatbot",
        "ai",
        "integration",
    ],
    classifiers=[
        "Development Status :: 2 - Pre-Alpha",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Operating System :: Unix",
        "Operating System :: MacOS :: MacOS X",
        "Operating System :: Microsoft :: Windows",
    ],
)
