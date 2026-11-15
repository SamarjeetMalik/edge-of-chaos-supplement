# Time stamps

This folder holds third-party time stamps. They are all hash-only: only SHA-256 digests were sent to the time-stamp services, never file contents.

## What was stamped

| Item | What it is | Receipts |
|---|---|---|
| `SHA256SUMS.txt` | SHA-256 digests of every file of this repository as it stood at the commit below, excluding this folder (2,869 files; the 39 protocol files and the four script-header registrations are among them) | `receipts/manifest.*`, `SHA256SUMS.txt.ots` |
| `COMMIT_STAMPED.txt` | the hash of the repository commit that the manifest describes | `receipts/commit.*`, `COMMIT_STAMPED.txt.ots` |
| an earlier version of the revised paper (PDF, 110 pages) | SHA-256 `74d4447f1e5c17f02618c7d2cf8f086142e5a99dfb54e71d9ffe670c2a9e2a3f`; the PDF is not in this repository | `receipts/paper_pdf_110pp.*` |
| an earlier 124-page version (with the uniqueness proof, before a presentation pass) | SHA-256 `89f856e67a8fdf54f9b871c14bf615d6a2cdabbf66fc24b28a7083f7e8b966d9`; the PDF is not in this repository | `receipts/paper_pdf_124pp.*` |
| **the revised paper (PDF, 125 pages), two earlier versions that differ only in the section on AI use (p. 17), now superseded** | SHA-256 `3fb7aba44fe07f47a86a4942b82ff13e106f1de42b8c5a455d3a87fa2ef3162e` and `fea09b1dd824007769178892f5de587e83a915d0ae0489b11174f58047f21910`. Correction: the first of these still names one earlier set of passages as unread by an author on p. 17, contrary to an earlier description here; it is retired. Neither PDF is in this repository | `receipts/paper_pdf_125pp_v8_if_signed.*` (the first), `receipts/paper_pdf_125pp_v8_pending.*` (the second) |
| **the revised paper (PDF, 125 pages), final version** | SHA-256 `ac4b5350fff416b5624fa06e8fb2c7497fe7e59b92bd9bbcb4e82cd61a2e5813`; differs from the version in the next row only in six small corrections after a last AI review of 15 November ("Registered" for "Pre-registered" in the abstract; the note to Table 2 moved into its caption; one pointer to a check in Appendix E and one split sentence in Appendix M; two pointers in the roadmap of Appendix A; the range F ≥ 6 stated in Lemmas 4 and 6) and the note of these in the section on AI use and Appendix N; says on p. 17 that an author read them. Not in this repository. FreeTSA 23:46:59 UTC, DigiCert 23:47:00 UTC (14 November); both verified against the PDF; the OpenTimestamps receipt is complete and carries Bitcoin block attestations, the earliest in block 975862 (mined 15 November 2026, 00:08 UTC) | `receipts/paper_pdf_125pp_v13_signed.*` |
| the revised paper (PDF, 125 pages), previous final version, superseded by the row above | SHA-256 `5974c6d9c9f859f22564907c7a62b9de1ca7b2eac6ff13748fd301439691f7f4`; differs from the version in the next row only in a sentence on the purpose of the paper at the end of the first paragraph of Section 1, shorter related-work sentences in Section 1 (same citations), three paragraph titles and one table pointer in Section 2, and the note of these edits in the section on AI use and Appendix N; says on p. 17 that an author read them. Not in this repository. FreeTSA 17:46:10 UTC, DigiCert 17:46:14 UTC (14 November); both verified against the PDF (a different PDF fails verification); the OpenTimestamps receipt is complete: it is anchored in Bitcoin block 975825 (mined 18:00 UTC on 14 November), and the merkle root of that block matches the receipt | `receipts/paper_pdf_125pp_v12_signed.*` |
| the revised paper (PDF, 125 pages), previous final version, superseded by the row above | SHA-256 `6052b47c65ec4e3a53e0b8df79135bf9c8612b8c739cfd7151efec50eb0cd33e`; differs from the version in the next row only in the range of the fits in the caption of Figure 4(b), a lemma pointer in the proof of Theorem U18, and the list of these two edits in the section on AI use and Appendix N; says on p. 17 that an author read the corrections. Not in this repository. FreeTSA 15:12:18 UTC, DigiCert 15:12:18 UTC (14 November); both verified against the PDF; the OpenTimestamps receipt is complete: it is anchored in Bitcoin block 975819 (mined 16:57 UTC on 14 November), and the merkle root of that block matches the receipt | `receipts/paper_pdf_125pp_v11_signed.*` |
| the revised paper (PDF, 125 pages), previous version, superseded by the row above | SHA-256 `aabf9b1ad30a41e7b6bcc371698916c6f9c8f273ae854f5a11a5f4437ac5b69c`; adds the corrections made after an outside AI review of the rendered paper on 14 November, and says on p. 17 that an author read them. Not in this repository. FreeTSA 15:02:55 UTC, DigiCert 15:02:56 UTC (14 November); both verified against the PDF; the OpenTimestamps receipt is complete: it is anchored in Bitcoin block 975819 (mined 16:57 UTC on 14 November), and the merkle root of that block matches the receipt | `receipts/paper_pdf_125pp_v10_signed.*` |
| the revised paper (PDF, 125 pages), previous final version, superseded by the row above | SHA-256 `f7fdfeb3a308044d9972f49b3aa522811f88763af17d69dda2a15aa22c8d49c2`; includes the corrections made after a further AI audit of 14 November, and says on p. 17 that an author read them. Not in this repository. FreeTSA 20:59:52 UTC, DigiCert 20:59:53 UTC (13 November); both verified against the PDF | `receipts/paper_pdf_125pp_v9_signed.*` |
| the protocol of the backward-signal test (S-h): digests of `experiments/PREREG_sh_backward.md`, `experiments/sh_backward.py` and `theory/uniqueness_pieces.py` | stamped **before the first run of the test**; the digest of the protocol is `ac76d8fa…`; the shipped copy of the protocol differs from the stamped file in one phrase (a time-zone name removed for double-blind review). A first version of the file, which carried a wrong time of day, was stamped a minute earlier and corrected before any run; its receipts are in `earlier/prereg_sh_backward_first_version/` | `receipts/prereg_sh_backward.*` |

Each item has three kinds of receipt:
* `*.freetsa.tsr`: RFC 3161 time-stamp response from one authority;
* `*.digicert.tsr`: RFC 3161 time-stamp response from a second authority;
* `*.tsq`: the request that was sent (a SHA-256 digest);
* `*.ots`: an OpenTimestamps receipt. The receipts for the current manifest, the current commit, the S-h protocol (`prereg_sh_backward.txt.ots`) and the three 125-page PDFs (`paper_pdf_125pp_v8_*.ots`, `paper_pdf_125pp_v9_signed.ots`, in block 975715) and the two later PDFs (`paper_pdf_125pp_v10_signed.ots`, `paper_pdf_125pp_v11_signed.ots`, both in block 975819) are complete: each carries a Bitcoin block attestation. The receipt of the previous final PDF (`paper_pdf_125pp_v12_signed.ots`) is complete as well, in block 975825. The receipt of the final PDF (`paper_pdf_125pp_v13_signed.ots`) was created on 15 November and is complete (earliest attestation in block 975862). The earlier receipts (`earlier/`, the 110-page PDF) are complete as well. A few receipts for superseded 124-page PDFs (`paper_pdf_124pp.ots`, `paper_pdf_124pp_final.ots`, `paper_pdf_124pp_v3.ots`) may still be pending; `ots upgrade FILE.ots` completes one, and `ots verify` checks it.

The RFC 3161 receipts for the current manifest and commit were issued on 13 November 2026 at 20:06 UTC, and those for the current PDFs at the same time; those of the S-h protocol were issued at 19:30 UTC the same day. Those of earlier manifests and commits (12 November, 13 November 07:06, 07:55, 16:08 and 16:45 UTC; the 16:08 UTC ones in `earlier/2026-11-13_1608Z/` are still pending at the Bitcoin step) and of the earlier PDFs are in `earlier/` and `receipts/`; the `.tsr` files show the exact times.

## Earlier receipts

`earlier/` holds the earlier manifests, commit hashes and their receipts: from 12 November 2026 (22:54 UTC; before `REPRODUCE_TIERS.md` was added) and from 13 November 2026 (07:06 UTC, in `earlier/2026-11-13_0706Z/`; before the supplement was rebuilt with the notes on provenance and on the width exponent, a scrub of one platform name from two protocol files, and the regenerated protocol index). They are kept because they are evidence for those earlier states; `verify.sh` checks only the current manifest.

## What they prove, and what they do not

They prove that the stamped files existed in exactly this form on 12 November 2026 (UTC), as attested by services that are not under the authors' control.

They do **not** show that any protocol was written earlier than that. A stamp made now cannot date a file earlier than now. The dates on which the registrations were written are the authors' own records (`../PREREG_INDEX.md`), and the index says for each protocol how it can and cannot be checked. These stamps do show that the protocol files, the scripts and the result files in this repository were not altered after that date. For any registration made from now on, the digest of its protocol should be stamped before the run it governs; that is the only way a time stamp can show that a protocol came first.

## How to check

```
bash verify.sh
```

`verify.sh` (a) checks every file against `SHA256SUMS.txt`, (b) checks the six RFC 3161 receipts of the manifest and the commit with OpenSSL 3 (it needs OpenSSL 3 with the `ts` command (the LibreSSL that ships with macOS fails the DigiCert check; set `OPENSSL=` to another build); the DigiCert receipts are checked against the system certificate store, the other authority against the certificate files in `receipts/ca/`), and (c) runs `ots verify` if the OpenTimestamps client is installed. The PDF receipts can be checked the same way against the PDF itself.

## A note on addresses

The `*.freetsa.tsr` receipts contain the signing certificate of that time-stamp authority, which names the authority's own contact address. It is the authority's, not ours.
