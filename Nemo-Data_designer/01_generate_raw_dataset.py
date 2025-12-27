

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import requests


def _join(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + "/" + path.lstrip("/")


def http_request(method: str, url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 60) -> requests.Response:
    headers = {"Accept": "application/json"}
    if payload is None:
        return requests.request(method, url, headers=headers, timeout=timeout)
    headers["Content-Type"] = "application/json"
    return requests.request(method, url, headers=headers, json=payload, timeout=timeout)


def http_json(method: str, url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 60) -> Any:
    """
    NDJSON-safe JSON helper.

    Returns:
      - dict if server returns a single JSON object
      - list[dict] if server returns NDJSON (one JSON object per line)
      - dict with {"raw_text": "..."} as fallback
    """
    resp = http_request(method, url, payload, timeout=timeout)

    if resp.status_code >= 400:
        raise RuntimeError(f"{method} {url} failed ({resp.status_code}): {resp.text}")

    text = (resp.text or "").strip()
    if not text:
        return {}

    # 1) Try classic JSON
    try:
        return resp.json()
    except Exception:
        pass

    # 2) Try NDJSON (JSON per line)
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except Exception:
            items.append({"raw_line": line})

    if items:
        return items

    return {"raw_text": text}


def http_download(url: str, out_path: str, timeout: int = 300) -> Tuple[str, str]:
    """Download binary content. Returns (content_type, saved_path)."""
    with requests.get(url, stream=True, timeout=timeout, headers={"Accept": "*/*"}) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"GET {url} failed ({r.status_code}): {r.text}")

        content_type = (r.headers.get("Content-Type", "") or "").lower()
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    return content_type, out_path


def save_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def tail_lines(text: str, n: int = 200) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-n:]) if len(lines) > n else text


# ---------------------------
# Data Designer Config
# ---------------------------

def build_config(include_llm: bool, model: str, temperature: float, top_p: float, max_tokens: int) -> Dict[str, Any]:
    columns = [
        {
            "column_type": "sampler",
            "name": "age",
            "sampler_type": "uniform",
            "params": {"low": 18.0, "high": 85.0, "decimal_places": 0},
            "convert_to": "int",
        },
        {
            "column_type": "sampler",
            "name": "sex",
            "sampler_type": "category",
            "params": {"values": ["M", "F"], "weights": [0.5, 0.5]},
        },
        {
            "column_type": "sampler",
            "name": "height_cm",
            "sampler_type": "uniform",
            "params": {"low": 145.0, "high": 200.0, "decimal_places": 0},
            "convert_to": "int",
        },
        {
            "column_type": "sampler",
            "name": "weight_kg",
            "sampler_type": "gaussian",
            "params": {"mean": 72.0, "stddev": 16.0, "decimal_places": 1},
            "convert_to": "float",
        },

        {
            "column_type": "expression",
            "name": "bmi",
            "dtype": "float",
            "expr": "{{ (weight_kg / ((height_cm/100.0) ** 2)) | round(1) }}",
        },

        {
            "column_type": "sampler",
            "name": "disease_main",
            "sampler_type": "category",
            "params": {
                "values": ["none", "hypertension", "diabetes", "ckd", "heart_failure"],
                "weights": [0.4, 0.25, 0.2, 0.08, 0.07],
            },
        },
        {
            "column_type": "sampler",
            "name": "sbp",
            "sampler_type": "gaussian",
            "params": {"mean": 128.0, "stddev": 16.0, "decimal_places": 0},
            "conditional_params": {
                "disease_main == 'hypertension'": {"mean": 150.0, "stddev": 15.0, "decimal_places": 0},
                "disease_main == 'heart_failure'": {"mean": 142.0, "stddev": 18.0, "decimal_places": 0},
                "disease_main == 'ckd'": {"mean": 138.0, "stddev": 18.0, "decimal_places": 0},
                "disease_main == 'none'": {"mean": 122.0, "stddev": 12.0, "decimal_places": 0},
            },
            "convert_to": "int",
        },
        {
            "column_type": "sampler",
            "name": "hba1c",
            "sampler_type": "gaussian",
            "params": {"mean": 5.6, "stddev": 0.5, "decimal_places": 1},
            "conditional_params": {
                "disease_main == 'diabetes'": {"mean": 7.8, "stddev": 1.1, "decimal_places": 1},
                "disease_main == 'none'": {"mean": 5.4, "stddev": 0.4, "decimal_places": 1},
            },
            "convert_to": "float",
        },
        {
            "column_type": "sampler",
            "name": "egfr",
            "sampler_type": "gaussian",
            "params": {"mean": 88.0, "stddev": 18.0, "decimal_places": 0},
            "conditional_params": {
                "disease_main == 'ckd'": {"mean": 52.0, "stddev": 12.0, "decimal_places": 0},
                "disease_main == 'heart_failure'": {"mean": 68.0, "stddev": 16.0, "decimal_places": 0},
            },
            "convert_to": "int",
        },

        # ---------------------------
        # FIX HERE: convert_to must be one of [float, int, str]
        # Data Designer does NOT accept "bool". We'll store 0/1 as int.
        # ---------------------------
        {
            "column_type": "sampler",
            "name": "diuretic",
            "sampler_type": "bernoulli",
            "params": {"p": 0.18},
            "conditional_params": {
                "disease_main == 'heart_failure'": {"p": 0.55},
                "disease_main == 'ckd'": {"p": 0.35},
            },
            "convert_to": "int",
        },

        # Optional convenience: a string boolean derived from 0/1
        {
            "column_type": "expression",
            "name": "diuretic_bool",
            "dtype": "str",
            "expr": "{% if diuretic == 1 %}true{% else %}false{% endif %}",
        },

        {
            "column_type": "sampler",
            "name": "salt_intake_self",
            "sampler_type": "category",
            "params": {"values": ["low", "medium", "high"], "weights": [0.2, 0.55, 0.25]},
        },
        {
            "column_type": "sampler",
            "name": "sugary_drinks",
            "sampler_type": "category",
            "params": {"values": ["none", "weekly", "daily"], "weights": [0.35, 0.4, 0.25]},
        },

        {
            "column_type": "expression",
            "name": "risk_level",
            "dtype": "str",
            "expr": (
                "{% if disease_main in ['heart_failure','ckd'] or egfr < 60 or sbp > 160 or hba1c > 8.0 %}"
                "high"
                "{% elif sbp > 140 or hba1c > 6.5 or disease_main in ['hypertension','diabetes'] %}"
                "medium"
                "{% else %}"
                "low"
                "{% endif %}"
            ),
        },
        {
            "column_type": "expression",
            "name": "sodium_base",
            "dtype": "int",
            "expr": "{% if risk_level == 'high' %}1500{% elif risk_level == 'medium' %}2000{% else %}2300{% endif %}",
        },
        {
            "column_type": "sampler",
            "name": "sodium_noise",
            "sampler_type": "gaussian",
            "params": {"mean": 0.0, "stddev": 200.0, "decimal_places": 0},
            "convert_to": "int",
        },
        {
            "column_type": "expression",
            "name": "sodium_mg_per_day",
            "dtype": "int",
            "expr": "{{ (sodium_base + sodium_noise) | int }}",
        },
    ]

    model_configs = []
    if include_llm:
        model_configs = [
            {
                "alias": "main_model",
                "model": model,
                "inference_parameters": {
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "max_tokens": int(max_tokens),
                },
            }
        ]
        columns.append(
            {
                "column_type": "llm-text",
                "name": "profile_note",
                "model_alias": "main_model",
                "prompt": (
                    "You are generating synthetic medical-nutrition profiles for an academic ML dataset.\n"
                    "Write 2 short sentences summarizing the patient context without identifiers.\n"
                    "Patient: age={{ age }}, sex={{ sex }}, height_cm={{ height_cm }}, weight_kg={{ weight_kg }}, "
                    "disease={{ disease_main }}, sbp={{ sbp }}, hba1c={{ hba1c }}, egfr={{ egfr }}, "
                    "diuretic={{ diuretic }}, salt_intake={{ salt_intake_self }}, sugary_drinks={{ sugary_drinks }}.\n"
                    "Return plain text only."
                ),
            }
        )

    return {"columns": columns, "model_configs": model_configs}


# ---------------------------
# Jobs / Logs
# ---------------------------

def create_job(base_url: str, config: Dict[str, Any], num_records: int, name: str, project: str) -> Dict[str, Any]:
    url = _join(base_url, "/v1/data-designer/jobs")
    candidates = [
        {"spec": {"config": config, "num_records": num_records, "name": name, "project": project}},
        {"metadata": {"name": name, "project": project}, "spec": {"config": config, "num_records": num_records}},
        {"name": name, "project": project, "spec": {"config": config, "num_records": num_records}},
        {"spec": {"config": config, "num_records": num_records}},
    ]
    last_err = None
    for payload in candidates:
        try:
            return http_json("POST", url, payload, timeout=180)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Create job failed for all payload candidates. Last error: {last_err}")


def get_job(base_url: str, job_id: str) -> Dict[str, Any]:
    return http_json("GET", _join(base_url, f"/v1/data-designer/jobs/{job_id}"), timeout=60)


def get_job_logs_text(base_url: str, job_id: str, timeout: int = 180) -> str:
    url = _join(base_url, f"/v1/data-designer/jobs/{job_id}/logs")
    resp = requests.get(url, timeout=timeout, headers={"Accept": "*/*"})
    if resp.status_code >= 400:
        raise RuntimeError(f"GET {url} failed ({resp.status_code}): {resp.text}")
    return resp.text or ""


def wait_job_done(
    base_url: str,
    job_id: str,
    poll_s: int = 5,
    timeout_s: int = 3600,
    logs_out_dir: str = "outputs",
    logs_tail_lines: int = 250,
) -> Dict[str, Any]:
    start = time.time()
    last_status = None

    while True:
        job = get_job(base_url, job_id)
        status = (job.get("status") or job.get("state") or job.get("phase") or "").upper()

        if status != last_status:
            print(f"[INFO] Job {job_id} status: {status}")
            last_status = status

        if status in {"COMPLETED", "SUCCEEDED", "SUCCESS"}:
            return job

        if status in {"FAILED", "ERROR", "CANCELED", "CANCELLED"}:
            try:
                logs_text = get_job_logs_text(base_url, job_id)
            except Exception as e:
                logs_text = f"[WARN] Could not fetch logs: {e}"

            log_path = os.path.join(logs_out_dir, f"job_{job_id}_logs.txt")
            save_text(log_path, logs_text)

            print(f"[ERROR] Job {job_id} ended with status={status}. Logs saved to: {log_path}")
            print("[ERROR] Logs tail:\n" + tail_lines(logs_text, logs_tail_lines))

            raise RuntimeError(f"Job {job_id} ended with status={status}. Full job:\n{json.dumps(job, indent=2)}")

        if time.time() - start > timeout_s:
            try:
                logs_text = get_job_logs_text(base_url, job_id)
                log_path = os.path.join(logs_out_dir, f"job_{job_id}_logs_timeout.txt")
                save_text(log_path, logs_text)
                print(f"[WARN] Timeout logs saved to: {log_path}")
            except Exception:
                pass
            raise TimeoutError(f"Timeout waiting job {job_id} (> {timeout_s}s). Last job:\n{json.dumps(job, indent=2)}")

        time.sleep(poll_s)


def print_preview(preview_res: Any) -> None:
    if isinstance(preview_res, list):
        print(f"[INFO] Preview OK (NDJSON). Messages={len(preview_res)}")
        for i, msg in enumerate(preview_res[:5]):
            try:
                print(f"[INFO] Preview msg[{i}]: {json.dumps(msg, ensure_ascii=False)[:1200]}")
            except Exception:
                print(f"[INFO] Preview msg[{i}]: {str(msg)[:1200]}")
    elif isinstance(preview_res, dict):
        print("[INFO] Preview OK (JSON). Keys:", list(preview_res.keys())[:30])
        for k in ["data", "rows", "preview", "result", "text", "records"]:
            if k in preview_res:
                v = preview_res[k]
                s = json.dumps(v, indent=2, ensure_ascii=False) if not isinstance(v, str) else v
                print("[INFO] Preview sample:\n", s[:1500])
                break
    else:
        print("[INFO] Preview OK (unknown type):", type(preview_res))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("NEMO_MICROSERVICES_BASE_URL", "http://localhost:8080"))
    ap.add_argument("--num-records", type=int, default=1000)
    ap.add_argument("--preview-n", type=int, default=10)
    ap.add_argument("--out", default="outputs/raw_dataset.csv")
    ap.add_argument("--download-analysis", action="store_true")
    ap.add_argument("--no-llm", action="store_true")

    ap.add_argument("--model", default=os.getenv("DATA_DESIGNER_MODEL", "meta/llama-3.3-70b-instruct"))
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.99)
    ap.add_argument("--max-tokens", type=int, default=512)

    ap.add_argument("--job-name", default="raw_dataset_job")
    ap.add_argument("--project", default="default")

    ap.add_argument("--logs-out-dir", default="outputs")
    ap.add_argument("--logs-tail-lines", type=int, default=250)

    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    include_llm = not args.no_llm

    print(f"[INFO] Base URL: {base_url}")
    print(f"[INFO] include_llm={include_llm} | num_records={args.num_records}")

    config = build_config(
        include_llm=include_llm,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    # Preview
    preview_url = _join(base_url, "/v1/data-designer/preview")
    preview_payload = {"config": config, "num_records": int(args.preview_n)}
    print(f"[INFO] Preview -> {preview_url}")
    preview_res = http_json("POST", preview_url, preview_payload, timeout=240)
    print_preview(preview_res)

    # Create job
    jobs_url = _join(base_url, "/v1/data-designer/jobs")
    print(f"[INFO] Create job -> {jobs_url} (num_records={args.num_records})")
    job_res = create_job(
        base_url=base_url,
        config=config,
        num_records=int(args.num_records),
        name=str(args.job_name),
        project=str(args.project),
    )

    # Extract job_id
    job_id = None
    if isinstance(job_res, dict):
        job_id = job_res.get("id") or job_res.get("job_id") or job_res.get("uuid")
        if not job_id and "metadata" in job_res and isinstance(job_res["metadata"], dict):
            job_id = job_res["metadata"].get("id") or job_res["metadata"].get("name")

    if not job_id:
        print("[ERROR] Could not find job_id in response:\n", json.dumps(job_res, indent=2)[:2000])
        return 2

    print(f"[INFO] Job created: {job_id}")

    # Wait completion (auto-fetch logs on ERROR)
    wait_job_done(
        base_url,
        str(job_id),
        poll_s=5,
        timeout_s=3600,
        logs_out_dir=args.logs_out_dir,
        logs_tail_lines=args.logs_tail_lines,
    )

    # Download dataset
    dataset_url = _join(base_url, f"/v1/data-designer/jobs/{job_id}/results/dataset/download")
    out_path = args.out
    print(f"[INFO] Download dataset -> {dataset_url}")
    ctype, saved = http_download(dataset_url, out_path)
    print(f"[INFO] Saved: {saved} | content-type={ctype}")

    if args.download_analysis:
        analysis_url = _join(base_url, f"/v1/data-designer/jobs/{job_id}/results/analysis/download")
        analysis_path = os.path.splitext(out_path)[0] + "_analysis.zip"
        print(f"[INFO] Download analysis -> {analysis_url}")
        ctype_a, saved_a = http_download(analysis_url, analysis_path)
        print(f"[INFO] Saved analysis: {saved_a} | content-type={ctype_a}")

    print("[INFO] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
