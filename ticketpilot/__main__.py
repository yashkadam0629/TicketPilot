"""Command line: python -m ticketpilot "my card has not arrived" """
import json
import sys

from .service import build_agent


def main():
    if len(sys.argv) < 2:
        print('usage: python -m ticketpilot "customer message"')
        sys.exit(1)
    result = build_agent().handle(" ".join(sys.argv[1:])).to_dict()
    keep = ["intent_label", "confidence", "queue_label", "priority", "sla_hours", "action",
            "reason", "reply", "provider", "latency_ms"]
    print(json.dumps({k: result[k] for k in keep}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
