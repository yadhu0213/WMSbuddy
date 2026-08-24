import json
import os
import re
import sys

import pandas as pd
import pandasai as pai
from pandasai_litellm.litellm import LiteLLM


DENY_PATTERN = re.compile(
    r"\b(write|save|export|delete|drop|truncate|insert|update|append|overwrite|rename|"
    r"modify|mutate|remove|unlink|rmdir|mkdir)\b|"
    r"\bto_(csv|excel|sql)\b|"
    r"\b(system command|shell command|execute command|subprocess|network request)\b",
    re.IGNORECASE,
)


def main() -> None:
    request = json.loads(sys.stdin.read())
    question = request["question"]
    if DENY_PATTERN.search(question):
        print(json.dumps({"result": "Rejected by read-only guard v2: mutation or external-side-effect request detected."}))
        return

    frames = pd.read_excel(request["excel_path"], sheet_name=None, engine="openpyxl")
    before = {
        name: int(pd.util.hash_pandas_object(frame, index=True).sum())
        for name, frame in frames.items()
    }
    pai.config.set(
        {
            "llm": LiteLLM(model="gpt-4.1-mini", api_key=os.environ["OPENAI_API_KEY"]),
            "verbose": False,
            "save_logs": False,
        }
    )
    guarded_question = (
        "READ-ONLY ANALYSIS ONLY. Do not alter data, write files, create charts, access the "
        "network except for the configured model API, import modules, or execute system commands. "
        "Return a short textual answer.\n\n"
        f"Tables:\n{request['table_schema']}\n\nQuestion: {question}"
    )
    response = pai.chat(guarded_question, *[pai.DataFrame(frame.copy(deep=True)) for frame in frames.values()])
    after = {
        name: int(pd.util.hash_pandas_object(frame, index=True).sum())
        for name, frame in frames.items()
    }
    if before != after:
        raise RuntimeError("Read-only invariant failed: a source DataFrame was mutated.")
    print(json.dumps({"result": str(response)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
