#!/usr/bin/env python3
"""Upload a local Hugging Face-format model folder to the Hub (private by default).

Uses the same pattern as verl.model_merger.BaseModelMerger.upload_to_huggingface.
Set HF_TOKEN (write) or run `huggingface-cli login`.

Example:
  python scripts/upload_hf_model.py \\
    --local_dir /path/to/actor_hf --repo_id your-user/my-model --private
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local_dir",
        type=str,
        required=True,
        help="Directory with merged HF model (config + weights + tokenizer).",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Hub repository id, e.g. username/model-name",
    )
    private_group = parser.add_mutually_exclusive_group()
    private_group.add_argument(
        "--private",
        dest="private",
        action="store_true",
        help="Create/use a private model repo (default).",
    )
    private_group.add_argument(
        "--public",
        dest="private",
        action="store_false",
        help="Create/use a public model repo.",
    )
    parser.set_defaults(private=True)
    args = parser.parse_args()

    import requests
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi()
    try:
        api.create_repo(repo_id=args.repo_id, private=args.private, exist_ok=True, repo_type="model")
    except HfHubHTTPError as e:
        if e.response.status_code == 401:
            print(
                "Hugging Face authentication failed. Set HF_TOKEN or run huggingface-cli login.",
                file=sys.stderr,
            )
        raise

    try:
        api.upload_folder(folder_path=args.local_dir, repo_id=args.repo_id, repo_type="model")
    except HfHubHTTPError as e:
        if e.response.status_code == 401:
            print("Authentication failed during upload.", file=sys.stderr)
        raise
    except requests.exceptions.ConnectionError as e:
        raise ConnectionError("Network error during upload.") from e

    print(f"Uploaded {args.local_dir} to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
