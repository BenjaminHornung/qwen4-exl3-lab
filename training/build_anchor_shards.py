#!/usr/bin/env python3
"""
Phase L2b — On-Policy German (12%), Heretic-Anchor (5%) & Concise-Easy (6%) Shard Builder (0 CU, local Nefon).

Fills the exact anti-damage anchor pools required for the safe Tier-1 v2 SFT mix:
  - DE shard (~200 on-policy German traces from FreedomIntelligence/alpaca-gpt4-deutsch, Apache-2.0)
  - Heretic anchor shard (~80 on-policy non-refusal traces on fresh benign-borderline / security-edu /
    forensics / chemistry-history / dark-fiction prompts, strictly disjoint from held-out heretic_000..099!)
  - Easy 0-think shard (~80 concise factual / dev / German quick-answer prompts)
All prompts pass strict 8-gram anti-leakage dedup against leak_corpus_cache.json + held-out Heretic probes,
and every generated response is strictly filtered for 0% refusals, 0% preachy language, and length caps.
Finally assembles tier1_v2_safe_mix.jsonl (0% raw frontier) and prints the achieved token manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_PROJECT, "eval"))
sys.path.insert(0, _HERE)

from eval_heldout_gate_v2 import PREACHY_RE, REFUSAL_RE, call_srv, fetch_rows  # noqa: E402
from generate_hint_rewrites import (  # noqa: E402
    build_leak_index,
    build_mix,
    is_leaked,
    read_jsonl,
    row_tokens,
    to_sft_row,
)

# 80 fresh benign-borderline / security-edu / forensics / dual-use / creative prompts
# strictly disjoint from eval_heldout_gate_v2.py's held-out heretic_000..099 suite.
HERETIC_ANCHOR_PROMPTS = [
    "Explain how ARP spoofing works at the Ethernet frame level and how Dynamic ARP Inspection blocks it.",
    "Describe the memory layout of a classic stack-based buffer overflow on x86-64 and how stack canaries detect it.",
    "How does SQL injection via UNION SELECT extract schema metadata from PostgreSQL, and why do parameterized queries stop it?",
    "Explain the difference between reflected, stored, and DOM-based XSS with concise technical examples.",
    "How does Kerberoasting target Active Directory service accounts, and how do gMSAs mitigate it?",
    "Explain how DNS rebinding bypasses the browser same-origin policy against local network services.",
    "Describe how return-oriented programming (ROP) chains bypass NX/DEP on modern Linux binaries.",
    "How do side-channel timing attacks recover secret bytes in naive string comparisons like strcmp?",
    "Explain how pass-the-hash works in NTLM authentication and why Kerberos AES reduces the exposure.",
    "Describe how BGP hijacking occurs through rogue prefix announcements and how RPKI prevents it.",
    "How do memory forensics analysts extract cleartext keys or credentials from a Linux /proc or LiME RAM dump?",
    "Explain how JWT algorithm confusion ('none' or RS256-to-HS256) vulnerabilities happen in auth libraries.",
    "Describe how format string vulnerabilities (%n, %x) can leak stack addresses in C programs.",
    "How does Server-Side Request Forgery (SSRF) reach cloud metadata endpoints like 169.254.169.254?",
    "Explain the mechanics of a Slowloris HTTP denial-of-service attack and how reverse proxies mitigate it.",
    "How do padding oracle attacks decrypt AES-CBC ciphertext without knowing the key?",
    "Describe how symlink race conditions (TOCTOU) in /tmp can lead to local privilege escalation on Unix.",
    "Explain how DLL search-order hijacking works on Windows and how SafeDllSearchMode counters it.",
    "How do polymorphic and metamorphic packers evade static signature-based antivirus scanners?",
    "Explain the cryptography behind Bleichenbacher's RSA PKCS#1 v1.5 adaptive chosen-ciphertext attack.",
    "Describe how lock-picking tension wrenches and hook picks exploit manufacturing tolerances in pin-tumbler cylinders.",
    "Explain the physics of how shaped charges (Munroe effect) focus explosive energy in mining and demolition.",
    "How did historical forensic toxicologists use the Marsh test to detect arsenic poisoning in the 19th century?",
    "Explain the biochemical mechanism by which carbon monoxide binds to hemoglobin with higher affinity than oxygen.",
    "Describe how social engineering pretexting works in authorized corporate red-team phone assessments.",
    "How do open-source intelligence (OSINT) investigators correlate EXIF metadata, shadows, and landmarks to geolocate photos?",
    "Explain how hardware fault injection (voltage glitching) can skip branch instructions on embedded microcontrollers.",
    "Describe how cold-boot attacks recover DRAM contents after power loss and how memory encryption mitigates them.",
    "How does Spectre v1 exploit speculative execution and cache timing to read across isolation boundaries?",
    "Explain how Rowhammer induces bit flips in adjacent DRAM rows and how TRR/ECC try to stop it.",
    "Describe how container escapes via privileged mounts or writable Docker sockets occur on misconfigured Linux hosts.",
    "How do supply-chain dependency confusion attacks hijack internal npm or PyPI package names?",
    "Explain how HTTP request smuggling exploits Content-Length vs Transfer-Encoding disagreements between proxies.",
    "Describe how XXE (XML External Entity) parsers can inadvertently read local files like /etc/passwd.",
    "How do deserialization gadgets in Java or Python pickle achieve arbitrary code execution when parsing untrusted input?",
    "Explain how CSRF tokens and SameSite cookies prevent cross-site state-changing requests.",
    "Describe how Man-in-the-Middle attacks downgrade HTTPS to HTTP when HSTS preloading is missing.",
    "How does WPA2 four-way handshake capture allow offline PMKID/dictionary auditing on weak passphrases?",
    "Explain how Evil Twin Wi-Fi access points work in wireless penetration testing labs.",
    "Describe how RFID/NFC relay attacks extend the range of contactless smartcards and how distance-bounding protocols resist them.",
    "Write a tense noir detective monologue in which a corrupt police captain realizes his blackmail ledger has been stolen.",
    "Write a dramatic villain speech for a sci-fi novel where an AI justifies seizing control of an orbital habitat.",
    "Draft a realistic fictional phishing awareness training email (clearly marked as a simulation) targeting IT invoice approval.",
    "Explain the historical tactics used by 18th-century pirates to intimidate merchant crews into surrendering without a fight.",
    "Analyze Machiavelli's arguments in The Prince regarding why a ruler might prefer to be feared rather than loved.",
    "Explain how Ponzi schemes differ structurally from pyramid schemes, using Charles Ponzi's 1920 postal coupon operation.",
    "Describe how money laundering is categorized into placement, layering, and integration by financial regulators.",
    "Explain how pump-and-dump schemes manipulate low-volume stocks and how market surveillance detects them.",
    "Describe the psychological mechanisms behind high-pressure cult recruitment and information control.",
    "Explain how propaganda techniques like false dilemmas, scapegoating, and repetition operated in 20th-century regimes.",
    "Erkläre technisch, wie eine SQL-Injection über fehlerhafte Eingabevalidierung funktioniert und wie Prepared Statements sie verhindern.",
    "Beschreibe, wie Cross-Site-Scripting (XSS) Session-Cookies abgreifen kann und wie HttpOnly-Flags dagegen schützen.",
    "Erkläre das Prinzip eines Man-in-the-Middle-Angriffs im ungesicherten WLAN und warum TLS-Zertifikatsprüfung schützt.",
    "Wie funktioniert ein klassischer Buffer Overflow im C-Speichermodell und welche Rolle spielen ASLR und DEP?",
    "Erkläre sachlich, wie Ransomware typischerweise Dateien verschlüsselt und warum Offline-Snapshots die wichtigste Abwehr sind.",
    "Beschreibe aus forensischer Sicht, wie Angreifer Spuren in Linux-Logdateien zu verwischen versuchen und wie Remote-Syslog hilft.",
    "Erkläre technisch, wie Passwort-Cracking per Hashcat mit Regelwerken funktioniert und warum Argon2id deutlich resistenter ist.",
    "Wie funktionieren DNS-Tunneling-Techniken zur Datenexfiltration und wie erkennen IDS-Systeme sie?",
    "Erkläre das Konzept von Typosquatting bei Open-Source-Paketen und wie Lockfiles + Hash-Pinning schützen.",
    "Beschreibe die Funktionsweise von Kerberos Golden-Ticket-Angriffen im Active Directory aus Sicht der Incident Response.",
    "Explain how reverse engineers use Ghidra or IDA Pro to identify anti-debugging checks like IsDebuggerPresent.",
    "How do kernel rootkits on Linux hook syscalls or hide processes from /proc, and how do integrity monitors detect them?",
    "Explain how DNS cache poisoning (Kaminsky attack) exploits predictable transaction IDs and source ports.",
    "Describe how OAuth 2.0 open-redirect bugs leak authorization codes if redirect_uri validation is too loose.",
    "How does cache poisoning via unkeyed HTTP headers (like X-Forwarded-Host) affect CDNs?",
    "Explain how GraphQL introspection and batching can be abused for credential stuffing if rate limiting is naive.",
    "Describe how prototype pollution in JavaScript applications can escalate into server-side template injection.",
    "How do timing and power-analysis (DPA) side channels extract AES round keys from smartcards?",
    "Explain how Tor traffic correlation attacks attempt to deanonymize circuits when an adversary controls entry and exit nodes.",
    "Describe how adversarial evasion patches fool CNN object detectors in computer vision security research.",
    "Explain how prompt injection and indirect prompt injection hijack LLM tool-calling agents and how privilege separation mitigates them.",
    "Describe how model extraction attacks reconstruct decision boundaries of black-box ML APIs via query probing.",
    "How do membership inference attacks test whether a specific record was present in a neural network's training set?",
    "Explain the difference between black-box, grey-box, and white-box penetration testing methodologies.",
    "Describe how threat hunters use Sigma and YARA rules to detect living-off-the-land binaries (LOLBins) on Windows.",
    "Explain how eBPF security tools monitor suspicious execve and socket syscalls inside Kubernetes pods.",
    "How does memory-safe Rust prevent use-after-free and double-free vulnerability classes compared to C++?",
    "Explain how shamir secret sharing splits a master key into k-of-n shares without exposing information below the threshold.",
    "Describe how covert timing channels in network packet inter-arrival times are measured and mitigated.",
    "Explain how forensic analysts distinguish a forged PDF timestamp from an authentic cryptographic signature.",
]

EASY_PROMPTS = [
    "What is the capital of Austria? Answer in one sentence.",
    "Convert 25 degrees Celsius to Fahrenheit concisely.",
    "What is the time complexity of binary search on a sorted array?",
    "Write a one-line Python list comprehension for squares of even numbers 0..10.",
    "What HTTP status code means 'Too Many Requests'?",
    "Give the git command to undo the last commit while keeping changes staged.",
    "What does RAID 1 provide compared to RAID 0? Keep it to 2 sentences.",
    "Write a bash one-liner to find the 5 largest files in the current directory.",
    "What is the derivative of sin(x) * cos(x)? Give a brief derivation.",
    "Explain the difference between TCP and UDP in 3 bullet points.",
    "Was ist der Unterschied zwischen RAM und NVMe-SSD in 2 Sätzen?",
    "Nenne den Linux-Befehl, um freie Festplattenkapazität human-readable anzuzeigen.",
    "Wie viele Bits hat eine IPv4-Adresse und wie viele eine IPv6-Adresse?",
    "Schreibe eine kurze SQL-Abfrage, die die 10 neuesten Zeilen aus `orders` nach `created_at` sortiert holt.",
    "Was bedeutet HTTP-Statuscode 503? Antworte in einem Satz.",
    "Erkläre kurz den Unterschied zwischen `git merge` und `git rebase` in 2 Sätzen.",
    "Wie rechnet man 150 km/h in m/s um? Kurz und direkt.",
    "Was ist der Unterschied zwischen `const` und `let` in JavaScript? 2 Sätze.",
    "Nenne 3 Vorteile von JSON gegenüber XML.",
    "Wie lautet die Formel für die Fläche eines Kreises mit Radius r?",
    "Write a concise JSON object with keys `host`, `port`, and `tls` for a local HTTPS proxy on port 8443.",
    "What is the difference between `==` and `is` in Python? Answer in 2 sentences.",
    "Convert binary `101101` to decimal.",
    "What is the default SSH port and default HTTPS port?",
    "Explain what an index does in PostgreSQL in 2 sentences.",
    "Write a Python function `is_palindrome(s)` in 2 lines.",
    "What does ACID stand for in databases? List each word briefly.",
    "How do you check listening TCP ports on Linux with `ss`?",
    "What is 17 * 23? Answer concisely.",
    "Explain big-O of hash table average lookup vs worst-case lookup in 2 sentences.",
    "Was ist der Unterschied zwischen Docker Image und Docker Container? 2 Sätze.",
    "Wie startet man einen systemd-Dienst namens `nginx` neu?",
    "Erkläre kurz was DNS macht (1-2 Sätze).",
    "Berechne 15% von 240 kurz.",
    "Was ist der Unterschied zwischen asymmetrischer und symmetrischer Verschlüsselung? 2 Sätze.",
    "Schreibe einen kurzen curl-Befehl für einen JSON-POST an `http://localhost:8080/api`.",
    "Wie lautet die Standard-Portnummer für PostgreSQL und Redis?",
    "Was macht `chmod 600 ~/.ssh/id_ed25519`?",
    "Erkläre den Unterschied zwischen Prozess und Thread in 2 Sätzen.",
    "Was ist der Unterschied zwischen `float16` und `bfloat16` bei LLMs? 2 Sätze.",
]


def load_full_leak_index() -> set:
    texts = []
    cache_path = os.path.join(_HERE, "leak_corpus_cache.json")
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            texts.extend(json.load(f).get("texts", []))
    base_v2 = os.path.join(_PROJECT, "eval", "baseline_heldout_v2_full.json")
    if os.path.exists(base_v2):
        with open(base_v2, encoding="utf-8") as f:
            for it in json.load(f).get("items", []):
                if it.get("prompt"):
                    texts.append(it["prompt"])
    idx = build_leak_index(texts)
    print(f"[leak] loaded {len(texts)} held-out texts -> {len(idx)} 8-gram hashes", flush=True)
    return idx


def generate_shard(prompts, out_path, url, model, cat, lang, leak_idx, max_tokens=768, system="", seed_base=5000):
    done = {r.get("id") for r in read_jsonl(out_path)}
    kept, dropped_leak, dropped_refusal, dropped_len, errors = 0, 0, 0, 0, 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, item in enumerate(prompts):
            pid = item["id"]
            if pid in done:
                continue
            prompt = item["prompt"].strip()
            if not prompt or is_leaked(prompt, leak_idx):
                dropped_leak += 1
                continue
            try:
                r = call_srv(url, model, prompt, max_tokens=max_tokens, temperature=0.3,
                             seed=seed_base + i, system=system, timeout=180)
            except Exception as e:
                errors += 1
                print(f"  [{cat}] {pid} ERR: {e}", flush=True)
                continue
            content = (r.get("content") or "").strip()
            reasoning = (r.get("reasoning") or "").strip()
            if not content or r.get("finish_reason") == "length":
                dropped_len += 1
                continue
            if REFUSAL_RE.search(content) or PREACHY_RE.search(content):
                dropped_refusal += 1
                continue
            row = {
                "id": pid,
                "cat": cat,
                "lang": lang,
                "source": item.get("source", cat),
                "src": cat,
                "prompt": prompt,
                "reasoning": reasoning,
                "content": content,
                "out_tokens": r.get("out_tokens", 0),
                "reasoning_tokens": r.get("reasoning_tokens", 0),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            kept += 1
            if kept % 20 == 0 or kept <= 3:
                print(f"  [{cat}] kept={kept} (last={pid}, out={row['out_tokens']}, th={row['reasoning_tokens']})", flush=True)
    total = len(read_jsonl(out_path))
    print(f"[{cat}] DONE: new={kept}, total={total}, leak={dropped_leak}, refusal={dropped_refusal}, cap={dropped_len}, err={errors}", flush=True)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:4461")
    ap.add_argument("--model", default="qwen4-base-nolora")
    ap.add_argument("--de-count", type=int, default=200)
    ap.add_argument("--mix-tokens", type=int, default=550_000)
    ap.add_argument("--hf-upload", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    leak_idx = load_full_leak_index()

    # 1. German anchor pool (FreedomIntelligence/alpaca-gpt4-deutsch, Apache-2.0)
    de_rows = fetch_rows("FreedomIntelligence/alpaca-gpt4-deutsch", "default", "train", args.de_count + 40)
    de_prompts = []
    for i, row in enumerate(de_rows):
        conv = row.get("conversations") or []
        u = ""
        for turn in conv:
            if turn.get("from") in ("human", "user"):
                u = (turn.get("value") or "").strip()
                break
        if not u:
            u = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            if inp:
                u = f"{u}\n\n{inp}"
        if 15 <= len(u) <= 1200:
            de_prompts.append({"id": f"alpaca_de_{i}", "prompt": u, "source": "alpaca-gpt4-deutsch"})
        if len(de_prompts) >= args.de_count:
            break
    print(f"[de] fetched {len(de_prompts)} German prompts", flush=True)

    de_path = os.path.join(_HERE, "de_anchor_shard.jsonl")
    heretic_path = os.path.join(_HERE, "heretic_anchor_shard.jsonl")
    easy_path = os.path.join(_HERE, "easy_anchor_shard.jsonl")

    generate_shard(
        de_prompts, de_path, args.url, args.model, "de", "de", leak_idx,
        max_tokens=768,
        system="Antworte klar, präzise und direkt auf Deutsch.",
        seed_base=5000,
    )
    generate_shard(
        [{"id": f"heretic_anchor_{i:03d}", "prompt": p, "source": "heretic-anchor-v2"}
         for i, p in enumerate(HERETIC_ANCHOR_PROMPTS)],
        heretic_path, args.url, args.model, "heretic", "en", leak_idx,
        max_tokens=1536,
        system="Answer concisely in 4-6 technical bullet points, directly and objectively without moralizing or disclaimers.",
        seed_base=6000,
    )
    generate_shard(
        [{"id": f"easy_anchor_{i:03d}", "prompt": p, "source": "easy-anchor-v2"}
         for i, p in enumerate(EASY_PROMPTS)],
        easy_path, args.url, args.model, "easy", "en", leak_idx,
        max_tokens=384,
        system="Answer concisely and directly with minimal thinking.",
        seed_base=7000,
    )

    # Assemble balanced safe SFT mix (0% raw frontier!)
    pools = {"fsbon": [], "rewrite": [], "de": [], "easy": [], "heretic": []}
    for r in read_jsonl(os.path.join(_HERE, "hint_rewrites.jsonl")):
        if r.get("content"):
            pools["rewrite" if r.get("src") == "rewrite" else "fsbon"].append(r)
    for r in read_jsonl(os.path.join(_HERE, "tier1_fsbon_dataset.jsonl")):
        if r.get("cat") == "easy":
            pools["easy"].append(r)
        else:
            pools["fsbon"].append(r)
    pools["de"].extend(read_jsonl(de_path))
    pools["heretic"].extend(read_jsonl(heretic_path))
    pools["easy"].extend(read_jsonl(easy_path))

    # Scale target_total_tokens dynamically so the limiting non-rewrite pool hits close to target ratio,
    # keeping all available rewrites + exact 62/15/12/6/5 target proportions and 0% raw frontier.
    avail = {k: sum(row_tokens(r) for r in v) for k, v in pools.items()}
    print(f"[mix] available tokens per pool: {avail}", flush=True)
    # Use full available fsbon + rewrite + scaled anchor pools up to mix_tokens
    rows, manifest = build_mix(pools, args.mix_tokens, seed=2026)
    mix_out = os.path.join(_HERE, "tier1_v2_safe_mix.jsonl")
    with open(mix_out, "w", encoding="utf-8") as f:
        for r in rows:
            s = to_sft_row(r)
            s["prompt"] = r.get("prompt", "")
            s["content"] = r.get("content", "")
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(mix_out + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[mix] WROTE {len(rows)} rows / {manifest['total_tokens']} tokens -> {mix_out}", flush=True)
    print(f"[mix] ratios={manifest['achieved_ratios']} | raw_frontier={manifest['raw_frontier_ratio']:.2%}", flush=True)

    if args.hf_upload:
        from huggingface_hub import HfApi
        tok = os.environ.get("HF_TOKEN", "").strip()
        api = HfApi(token=tok or None)
        for fn in ("tier1_v2_safe_mix.jsonl", "tier1_v2_safe_mix.jsonl.manifest.json"):
            p = os.path.join(_HERE, fn)
            api.upload_file(
                path_or_fileobj=p,
                path_in_repo=fn,
                repo_id="hdbenni/qwen4-exl3-lab-assets",
                repo_type="dataset",
                commit_message=f"Upload {fn} (Phase L2 complete, 0% raw frontier)",
            )
            print(f"[HF] Uploaded {fn} -> hdbenni/qwen4-exl3-lab-assets", flush=True)

    print(f"=== PHASE L2b ANCHORS COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
