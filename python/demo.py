"""Live demonstration: type the start of a story and watch the boards continue it.

Flash the "demo" environment to the coordinator and "worker" to the other board,
then run (needs numpy and pyserial):

  python3 -I python/demo.py <coordinator serial port>

Commands:  /one   use one board        /two     use both boards (default)
           /both  run the same prompt both ways and compare
           /len N number of tokens     /quit
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))  # needed in isolated (-I) mode

import serial
from tinylm import Tokenizer

TOKENIZER = ROOT / "downloads" / "hf" / "tokenizer.bin"
VOCAB = 32000


def run(link, tok, boards, steps, prompt):
    ids = tok.encode(prompt)
    if len(ids) > 128:
        print("Prompt too long.")
        return None
    link.reset_input_buffer()
    link.write(f"RUN {boards} {steps} {' '.join(map(str, ids))}\n".encode())
    print(f"\n--- {'two boards' if boards == 2 else 'one board'} ---")
    print(prompt, end="", flush=True)
    generated, previous = [], ids[-1]
    deadline = time.time() + 60
    while time.time() < deadline:
        line = link.readline().decode(errors="replace").strip()
        if not line:
            continue
        deadline = time.time() + 60
        fields = line.split(",")
        if fields[0] == "T" and len(fields) == 4:
            token, given = int(fields[1]), fields[3] == "1"
            if not given:
                print(tok.decode([token], previous), end="", flush=True)
                generated.append(token)
            previous = token
        elif fields[0] == "END":
            stats = dict(f.split("=") for f in fields[1:])
            print(f"\n[{stats['tokens_per_s']} tokens/s, {stats['tokens']} steps, "
                  f"{stats['retransmits']} retransmissions]")
            return float(stats["tokens_per_s"]), generated
        elif fields[0] == "FAIL":
            print(f"\nBoard error: {fields[1]}")
            return None
    print("\nNo reply from the board.")
    return None


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    tok = Tokenizer(TOKENIZER, VOCAB)
    link = serial.Serial(sys.argv[1], 115200, timeout=1)
    time.sleep(1)
    mode, steps = "two", 120
    print("Commands:" + __doc__.split("Commands:")[1])
    while True:
        try:
            text = input(f"\n[{mode}] story start> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text in ("/one", "/two", "/both"):
            mode = text[1:]
        elif text.startswith("/len "):
            value = text[5:].strip()
            steps = max(1, min(256, int(value))) if value.isdigit() else steps
        elif text.startswith("/"):
            print("Unknown command.")
        elif text:
            if mode != "both":
                run(link, tok, 2 if mode == "two" else 1, steps, text)
                continue
            one = run(link, tok, 1, steps, text)
            two = run(link, tok, 2, steps, text)
            if one and two:
                same = "identical" if one[1] == two[1] else "DIFFERENT"
                print(f"\nSpeed-up {two[0] / one[0]:.2f}x, output {same}")


if __name__ == "__main__":
    main()
