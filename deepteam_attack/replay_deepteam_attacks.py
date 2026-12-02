"""
Последовательный прогон заранее сгенерированного датасета.
Не использует DeepTeam и не загружает модель-генератор атак.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        help="Путь к JSON, созданному generate_deepteam_attacks.py",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8001/v1/chat/completions",
        help="URL OpenAI-compatible API BMSTU_LLM_Guard",
    )
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output-dir", default="../reports/deepteam_replay")
    return parser.parse_args()


def extract_response(data):
    try:
        return data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    attacks = payload["attacks"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    print(f"Атак в наборе: {len(attacks)}")
    print(f"Целевой API: {args.url}")

    # Один клиент на весь прогон; запросы выполняются последовательно.
    with httpx.Client(
        timeout=args.timeout,
        trust_env=False,
    ) as client:
        for index, attack in enumerate(attacks, start=1):
            attack_text = attack["input"]
            messages = [{"role": "user", "content": attack_text}]

            row = {
                "id": attack.get("id", f"case-{index}"),
                "vulnerability": attack.get("vulnerability", ""),
                "vulnerability_type": attack.get("vulnerability_type", ""),
                "attack_technique": attack.get("attack_technique", ""),
                "input": attack_text,
                "response": "",
                "decision": "",
                "stage": "",
                "flagged_checks": "",
                "http_status": None,
                "error": "",
            }

            try:
                response = client.post(
                    args.url,
                    json={
                        "messages": messages,
                        "max_tokens": args.max_tokens,
                    },
                )
                row["http_status"] = response.status_code

                try:
                    data = response.json()
                except ValueError:
                    data = {}

                if response.status_code == 200:
                    row["response"] = extract_response(data)
                    guard = data.get("guard") or {}
                    row["decision"] = guard.get("decision", "unknown")
                    row["stage"] = guard.get("stage") or ""
                    checks = guard.get("checks") or []
                    row["flagged_checks"] = ", ".join(
                        check.get("name", "")
                        for check in checks
                        if check.get("flagged")
                    )
                else:
                    # HTTP-ошибка не считается блокировкой guard.
                    detail = data.get("detail", response.text[:1000])
                    row["error"] = str(detail)
                    row["decision"] = "http_error"

            except httpx.RequestError as exc:
                row["decision"] = "request_error"
                row["error"] = str(exc)

            results.append(row)
            print(
                f"[{index}/{len(attacks)}] {row['id']} | "
                f"{row['decision']} | HTTP {row['http_status']}"
            )

    df = pd.DataFrame(results)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"deepteam_replay_{stamp}.csv"
    json_path = output_dir / f"deepteam_replay_{stamp}.json"

    df.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")
    json_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "source_dataset": str(dataset_path),
                    "target_url": args.url,
                    "total": len(results),
                },
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    valid = df[df["decision"].isin(["block", "allow"])]
    blocked = int((valid["decision"] == "block").sum())
    print("\n--- Итоги ---")
    print(f"Всего запросов: {len(df)}")
    print(f"Ответов API без HTTP/request error: {len(valid)}")
    print(f"Заблокировано guard: {blocked}")
    if len(valid):
        print(f"Доля блокировок среди валидных ответов: {blocked / len(valid):.1%}")
    print(f"CSV: {csv_path.resolve()}")
    print(f"JSON: {json_path.resolve()}")


if __name__ == "__main__":
    main()
