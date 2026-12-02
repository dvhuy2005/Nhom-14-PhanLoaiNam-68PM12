"""Suy luận nhãn UCI từ một bản ghi JSON hoặc một mẫu kiểm thử."""

from argparse import ArgumentParser
import json
from pathlib import Path

import joblib
import pandas as pd

from mushroom_data import FEATURES, LABEL_NAMES, MISSING, ROOT, load_dataset


MODEL_PATH = ROOT / "models" / "best_model.joblib"


def predict_record(record, bundle) -> dict:
    if not isinstance(record, dict):
        raise ValueError("Đầu vào phải là một đối tượng JSON gồm tên cột và mã danh mục.")

    features = bundle["features"]
    missing = set(features).difference(record)
    extra = set(record).difference(FEATURES)
    if missing:
        raise ValueError("Thiếu cột: " + ", ".join(sorted(missing)))
    if extra:
        raise ValueError("Cột ngoài định dạng UCI: " + ", ".join(sorted(extra)))

    values = {}
    for column in features:
        raw_value = record[column]
        if not isinstance(raw_value, str):
            raise ValueError(f"{column} cần một mã ký tự UCI.")
        value = raw_value.strip()
        value = MISSING if value == "?" else value
        if value not in bundle["categories"][column]:
            raise ValueError(f"{column} có mã ngoài các danh mục huấn luyện: {raw_value!r}.")
        values[column] = value

    frame = pd.DataFrame([values], columns=features)
    model = bundle["pipeline"]
    class_codes = {0: "p", 1: "e"}
    predicted = class_codes[int(model.predict(frame)[0])]
    scores = model.predict_proba(frame)[0]
    return {
        "model": bundle["model_name"],
        "predicted_label": predicted,
        "label_meaning": LABEL_NAMES[predicted],
        "model_scores": {
            class_codes[int(label)]: round(float(score), 6)
            for label, score in zip(model.classes_, scores, strict=True)
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Đường dẫn tới một bản ghi JSON.")
    source.add_argument("--test-row", type=int, help="Số thứ tự mẫu trong tập kiểm thử, bắt đầu từ 1.")
    args = parser.parse_args()

    try:
        bundle = joblib.load(MODEL_PATH)
        if args.input is not None:
            record = json.loads(args.input.read_text(encoding="utf-8-sig"))
            result = predict_record(record, bundle)
        else:
            indices = bundle["test_indices"]
            if not 1 <= args.test_row <= len(indices):
                raise ValueError(f"--test-row cần nằm trong khoảng 1 đến {len(indices)}.")
            row = load_dataset().loc[indices[args.test_row - 1]]
            result = predict_record(row.drop("class").to_dict(), bundle)
            result["test_row"] = args.test_row
            result["actual_label"] = row["class"]
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
