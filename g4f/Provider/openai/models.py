default_model = "auto"
# ChatGPT web image slug, not the API's gpt-image-1 family:
# gpt-image-1.5 / gpt-image-1-mini / chatgpt-image-latest shut down in
# the API on 2026-12-01 (replacements gpt-image-2.6-sunburst/flare),
# while "gpt-image" is still the name the web surface and the
# Pollinations catalog list for image generation.
default_image_model = "gpt-image"
image_models = [default_image_model]
# Only names with no past OpenAI API shutdown are advertised.
# gpt-5/o3 (and mini/nano/pro variants) shut down 2026-12-11 and
# o1/o1-mini/o3-mini/o4-mini/gpt-4 on 2026-10-23; they stay below as
# aliases to "auto" so legacy configs resolve to the backend's
# default routing instead of sending a dead slug.  The verified API
# replacements (gpt-6.2-sol, gpt-6.1-terra, gpt-6-luna) are not
# advertised here: their ChatGPT web slugs are unverified, and an
# unknown slug is passed through untouched for accounts that have it.
text_models = [
    default_model,
    "gpt-5-2",
    "gpt-5-1",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.5",
    "gpt-4o",
    "gpt-4o-mini",
]
vision_models = text_models
models = text_models + image_models
model_aliases = {
    "gpt-5.2": "gpt-5-2",
    "gpt-5.1": "gpt-5-1",
    "gpt-4.1": "gpt-4-1",
    "gpt-4.1-mini": "gpt-4-1-mini",
    "gpt-4.5": "gpt-4-5",
    "dall-e-3": default_image_model,
    # Dead names (see above): resolve to the default routing / image
    # model instead of being sent upstream.
    "gpt-5": default_model,
    "gpt-5-mini": default_model,
    "gpt-5-nano": default_model,
    "gpt-5-pro": default_model,
    "gpt-4": default_model,
    "o1": default_model,
    "o1-mini": default_model,
    "o3": default_model,
    "o3-pro": default_model,
    "o3-mini": default_model,
    "o3-mini-high": default_model,
    "o4-mini": default_model,
    "o4-mini-high": default_model,
    "gpt-image-1": default_image_model,
    "gpt-image-1.5": default_image_model,
    "gpt-image-1-mini": default_image_model,
    "chatgpt-image-latest": default_image_model,
}
