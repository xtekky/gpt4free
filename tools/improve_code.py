"""Let a model improve a Python file: ``g4f tool improve_code <file>``.

The file is overwritten with the answer, so commit it first.
"""
import argparse
import re

import g4f


def read_code(text):
    if match := re.search(r"```(python|py|)\n(?P<code>[\S\s]+?)\n```", text):
        return match.group("code")


parser = argparse.ArgumentParser(prog="g4f tool improve_code", description="Let a model improve a Python file.")
parser.add_argument("path", nargs="?", help="Python file; it is overwritten (default: ask)")
parser.add_argument("--model", default=g4f.models.default, help="model to use")
args = parser.parse_args()
path = args.path or input("Path: ")

with open(path, "r") as file:
    code = file.read()

prompt = f"""
Improve the code in this file:
```py
{code}
```
Don't remove anything.
Add typehints if possible.
Don't add any typehints to kwargs.
Don't remove license comments.
"""

print("Create code...")
response = []
for chunk in g4f.ChatCompletion.create(
    model=args.model,
    messages=[{"role": "user", "content": prompt}],
    timeout=300,
    stream=True,
):
    response.append(chunk)
    print(chunk, end="", flush=True)
print()
response = "".join(response)

if code := read_code(response):
    with open(path, "w") as file:
        file.write(code)
