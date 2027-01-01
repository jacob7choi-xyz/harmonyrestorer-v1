# ADR-011: Uploads Through Short-Lived S3 Grants

**Date:** 2026-12-09

**Status:** proposed

---

## Context

The hosted backend is one AWS Lambda function behind a function URL (ADR 009). A synchronous Lambda request is limited to 6 MB, so ADR 009 decision 8 caps uploads at 4 MiB on that deployment, while the app's own default is 50 MiB (`backend/app/config.py:114`). The aim is to restore recordings of four to five minutes, which do not fit in 4 MiB in common formats:

| Format of a 5-minute recording | Size | Fits 4 MiB | Fits 50 MiB |
|---|---|---|---|
| MP3 at 128 kb/s | 4.8 MB | no | yes |
| MP3 at 192 kb/s | 7.2 MB | no | yes |
| MP3 at 320 kb/s | 12.0 MB | no | yes |
| WAV, 44.1 kHz, 16-bit stereo | 52.9 MB | no | no (about 4 min 57 s fits) |

The MP3 and WAV sizes are bitrate times 300 seconds. A FLAC file of the same recording is smaller than the WAV by an amount that depends on the audio; it was not measured here.

ADR 009 ("Stage 2") and ADR 010 (Open Questions) leave larger uploads on Lambda to a later record, by way of upload grants: the browser sends the file straight to storage with a short-lived signed grant, so the file never passes through the function.

### What the code has today

Read at commit `bedf7da` on 2026-12-09:

- No S3, `boto3`, `botocore` or presigned-URL code exists in any tracked file, branch, stash or pull request, and `boto3` is not a dependency (`pyproject.toml`, `uv.lock`).
- The `FileStore` port (`backend/app/services/file_store.py:12-47`) stores result files only. Its one adapter is local, and `build_file_store` accepts only `local`; `backend/tests/test_config.py:297-303` asserts that `FILE_STORE=s3` is refused.
- The upload route (`backend/app/routes/denoise.py:218-401`) reads the body into memory with a cap of `MAX_UPLOAD_BYTES` plus one byte, checks the extension and magic bytes, takes an admission slot, reserves bytes in the artifact budget, writes the file, decodes it with ffmpeg under the fail-closed duration cap, creates the job and runs inference before replying. The function is 183 lines.
- The rate limiter covers `POST /api/v1/denoise` and `GET /api/v1/download/` only (`backend/app/middleware.py:19-30`).
- The function's execution role may write its own logs and nothing else (`docs/aws-stage-1-runbook.md`, step 5). The deploy role cannot change the function's configuration (runbook, step 11).
- The kill switch sets the function URL's authentication to `AWS_IAM` when the busy alarm fires (`ops/kill_switch/handler.py:74-76`). It does not touch any other resource.

### What AWS's documentation says

Read on 2026-12-10:

- A POST policy's `content-length-range` condition "Specifies the minimum and maximum allowable size for the uploaded content" (S3 Developer Guide, HTTPPOSTForms). The same guide's POST policy example requires an exact `x-amz-meta-uuid` value. The pages read give no size control for a presigned PUT.
- "You can use the presigned URL multiple times, up to the expiration date and time." For a URL signed with role credentials, "The presigned URL expires when the role session expires, even if you specify a longer expiration time" (S3 User Guide, using-presigned-url). The pages read do not say whether a POST policy can likewise be used more than once.
- `HeadObject` returns the object's `ContentLength` and its user `Metadata` (boto3 `head_object` reference).
- New objects are encrypted with SSE-S3 by default since 5 January 2023, and new buckets default to the "Bucket owner enforced" object ownership setting, with ACLs disabled (S3 User Guide).
- After a lifecycle rule's expiry, "There may be a delay between the expiration date and the date at which Amazon S3 removes an object", and expired objects are not charged for storage (S3 User Guide).
- Lambda's `/tmp` can be set between 512 MB and 10,240 MB (Lambda Developer Guide). The function has 2,048 MB (ADR 009 decision 7).
- Prices in `us-east-1`, from the S3 price list file (publication date 2026-12-10): Standard storage $0.023 per GB-month for the first 50 TB, PUT and POST requests $0.005 per 1,000, GET requests $0.0004 per 1,000, and data transfer into S3 from the internet $0.00 per GB.

These are the documentation's statements. The behaviours this design depends on are tested on the deployed function before the hosted limit is raised (Acceptance tests).

## Decision

1. **Uploads go to a private S3 bucket through a presigned POST.** The flow has three requests:
   - `POST /api/v1/uploads` with the file name returns an upload ID and a presigned POST.
   - The browser posts the file to S3 with that grant.
   - `POST /api/v1/uploads/{upload_id}/denoise` starts the job. It returns the same response as `POST /api/v1/denoise` today, and the browser polls for status as it does now.

   A presigned PUT is not used, because the pages read give it no size control.

2. **Each grant is for one object, fixed by the server.** The upload ID is a server-generated UUID, and the object key is `uploads/{upload_id}`. The POST policy fixes:
   - the bucket and the exact key;
   - `content-length-range` from 1 to `MAX_UPLOAD_BYTES`;
   - an exact `x-amz-meta-ext` value: the file extension, checked against the existing allowlist when the grant is issued.

   The grant carries its own state in the object's metadata, so the server keeps no record of issued grants, and an environment replaced between the grant and the start does not lose it. The grant expires after `UPLOAD_GRANT_SECONDS`, 300 by default, and is signed with Signature Version 4.

3. **The start route trusts nothing the browser sent to S3.** In order:
   1. Validate the upload ID as a canonical UUID.
   2. Read the object's size, metadata and last-modified time with `HeadObject`. A missing object gives 404.
   3. Refuse an object larger than `MAX_UPLOAD_BYTES`, an extension outside the allowlist, or one older than `UPLOAD_START_SECONDS`, 900 by default.
   4. Take the admission slot and reserve bytes in the artifact budget, before any download. The reservation uses `MAX_UPLOAD_BYTES` rather than the object's size, so the reservation cannot change between the check and the download.
   5. Stream the object to a temporary file in `upload_dir`, stopping with an error past `MAX_UPLOAD_BYTES` plus one byte.
   6. Delete the object.
   7. Run the same magic-byte check, ffmpeg decode, fail-closed duration check, job creation and inference as `POST /api/v1/denoise`.

   A refusal by a job cap, checked before step 4 since 2027-01-01 (UTC), or at step 4 (admission or budget), leaves the object in place, so the browser can retry the start. A cap reached during steps 5 to 7 is refused when the job is recorded, after the object is deleted. Every other refusal, and every finished, failed or rejected job, deletes the object. Deleting the object at step 6 means each uploaded object is processed at most once; the note below covers a grant used for a second upload. Within one process, an upload ID whose start is in progress is refused with 409; reserved concurrency of 1 (ADR 009) means one process handles all requests.

   > **Note:** Added on 2027-01-01 (UTC). Acceptance test 2 found on 2026-12-13 that S3 accepts a second POST with the same grant within its lifetime and replaces the object (`docs/aws-stage-1-runbook.md`, step 13.4). A grant is therefore for one key, not one upload: after a start deletes the object, the same grant can create it again until the grant expires, and by reading the code, not tested, a later start within `UPLOAD_START_SECONDS` could process it, since the new object's last-modified time is recent. Each such start still passes every check in this decision and counts against the upload rate limit and the job caps. Enforcing one upload per grant would need a record of used grants, which the server does not keep (decision 2).

4. **The shared upload phases are extracted before any S3 code.** `denoise_audio` is split into named phases (validation, admission and reservation, decode, job creation, inference) that both routes call, in a separate change with no change in behaviour. The S3 route must not have its own copy of the checks that guard inference.

5. **A new port, `UploadGrants`, with an S3 adapter.** `UPLOAD_GRANTS` selects it: `none` (the default) or `s3`, with `UPLOAD_BUCKET` required for `s3`. The grant routes exist only when `UPLOAD_GRANTS=s3`. `POST /api/v1/denoise` stays, so local and Docker use need no AWS. `FileStore` keeps result files, which stay on the function's local disk in this stage, and downloads keep the download guard (ADR 010, section 3).

6. **Both new routes are rate-limited** per client identity, using the existing limiter and client identity (`backend/app/middleware.py`, `backend/app/client_identity.py`):
   - The grant route has its own counter, with the upload limit's settings (10 per 60 s by default, and 10 per 1,200 s on the Lambda function, ADR 009 decision 9).
   - The start route counts against the upload limit, as `POST /api/v1/denoise` does.

7. **The bucket is private and short-lived:**
   - in `us-east-1`, the function's region;
   - all four Block Public Access settings on;
   - object ownership "Bucket owner enforced";
   - SSE-S3;
   - a bucket policy that denies requests without TLS (`aws:SecureTransport` false);
   - versioning off;
   - a lifecycle rule that expires objects under `uploads/` after 1 day;
   - CORS allowing only `https://harmonyrestorer.online`, method `POST`.

8. **The execution role gains three object actions on one prefix, and `s3:ListBucket` on the bucket:** `s3:PutObject` (needed to sign the POST), `s3:GetObject` (for `HeadObject` and the download) and `s3:DeleteObject`, all on `arn:aws:s3:::{bucket}/uploads/*`, and `s3:ListBucket` on `arn:aws:s3:::{bucket}`.

   > **Note:** Amended on 2026-12-12, before the policy was applied. As first written, this decision gave the role no bucket-level action. The S3 API reference for `HeadObject` and `GetObject` (Permissions section, read on 2026-12-12) says that without `s3:ListBucket`, a request for a key that does not exist returns 403 instead of 404. The adapter treats only `404`, `NoSuchKey` and `NotFound` as a missing object (`backend/app/services/upload_grants.py:27`), so a start for a missing upload would have returned 503 instead of decision 3's 404. What the action adds: anyone holding the role's credentials could already read, replace or delete an upload whose ID they know, and with `s3:ListBucket` they can also list the keys, which are the upload IDs (see Security). The alternative not chosen was treating 403 as a missing object in the adapter, which would report a real permission fault as a missing upload.

9. **The kill switch is unchanged.** Grants already issued stay usable for up to `UPLOAD_GRANT_SECONDS` after the function URL is closed, and the bytes they upload expire with the lifecycle rule. The switch is not given permission over the bucket or the role. See Consequences for what this costs at most.

10. **The hosted upload limit rises to 50 MiB** (`MAX_UPLOAD_BYTES=52428800` on the function, `VITE_MAX_UPLOAD_MB=50` for the frontend build), only after the acceptance tests pass. The duration cap stays at 600 s. With OpGAN, the reservation at 50 MiB and 600 s is 129,360,384 bytes, under the function's 1 GiB `MAX_ARTIFACT_BYTES`; this is the reservation formula in `backend/app/routes/denoise.py:288-292` with the 50 MiB term in place of 4 MiB.

11. **The frontend uploads through a grant when built with `VITE_UPLOAD_MODE=grant`,** and directly otherwise. Its Content Security Policy must allow the bucket's endpoint in `connect-src`. That is part of the frontend change.

12. **Tests use botocore's `Stubber`** for the S3 adapter, so no new test dependency is added, plus the acceptance tests below on the deployed function.

### Acceptance tests on the deployed function

The hosted limit stays at 4 MiB until each of these has passed and been recorded in the runbook:

1. A grant's size bounds: 0 bytes, 1 byte, exactly `MAX_UPLOAD_BYTES` and one byte over. Record which are accepted and the status S3 returns for a refusal.
2. A second POST with the same grant before it expires. Record whether S3 accepts it.
3. A POST after the grant's expiry is refused.
4. A POST that changes `x-amz-meta-ext` or the key is refused.
5. Anonymous `GetObject` and `ListBucket` on the bucket return 403, and a non-TLS request is refused.
6. A CORS preflight from another origin is refused.
7. Starting the same upload twice creates one job; starting a missing upload gives 404.
8. A start refused because the backend is busy leaves the object, and a later start succeeds. On the function the refusal is Lambda's 429, not the app's 503 (see the note below).
9. A five-minute recording of 5 to 10 MB completes end to end, and its object is gone afterwards.
10. The lifecycle rule is in place (`get-bucket-lifecycle-configuration`).

> **Note:** Amended on 2026-12-13, after tests 1 to 8 and 10 ran on the function. Two refusals the app can give cannot be produced there: decision 3's 409 for a start already in progress, and the admission 503 that test 8 first named. The start route holds its request until inference ends (`backend/app/routes/denoise.py:466`), and reserved concurrency of 1 (ADR 009) makes Lambda refuse a second request with 429 before the app sees it. Both refusals stay in the code and are covered by unit tests against a fake store, not S3 (`backend/tests/test_upload_routes.py`: `test_busy_admission_keeps_the_object_for_a_retry` and `test_a_start_already_in_progress_is_409`). Test 8 was run on the function as now written: a start sent while another job ran got Lambda's 429, its object stayed, and a later start of the same upload succeeded. The results are recorded in the runbook, step 13.4.

### Security

- The new boundary is the browser's POST to S3, which no app check sees. The grant limits the key, the size and the extension; the start route checks size and metadata again and keeps the magic-byte check, the decode and the fail-closed duration check (ADR 010, Security).
- An upload ID is a bearer secret, as a job ID is today: it is returned only to the request that asked for the grant, and it is a random UUID. The start route does not tie it to a client identity, because one person's address can change between requests.
- Clients never receive a GET grant. The presigned POST's signature travels in the form fields, not in a URL, and the grant response is not logged.

## Consequences

### Positive

- Uploads up to 50 MiB, which covers five-minute recordings in MP3 and FLAC, reach the hosted backend.
- The upload body no longer passes through the function's memory, and the artifact budget's reservation formula stays the same.
- The grant needs no server-side record, so it survives an environment being replaced.

### Negative

- Three requests per upload instead of one, and an S3 bucket, a role change and a CORS rule to set up and keep.
- Grants issued before the kill switch fires stay usable for up to 5 minutes. The cost of S3 abuse is bounded by the rate limit and the lifecycle rule. At 10 grants per minute from one client identity, each with a 50 MiB upload, one day is 14,400 uploads, about 703 GiB. Stored for up to two days before removal, which the lifecycle page does not promise, that is about $1.08 of storage at $0.023 per GB-month, plus $0.07 for the POST requests. With the Lambda function's limit of 10 per 1,200 s (ADR 009 decision 9), the same arithmetic gives 720 uploads a day, about 35 GiB, about $0.05 of storage and under $0.01 for the POST requests. This scales with the number of client identities an attacker controls. The $20 budget sends email; it does not stop spending (ADR 009 decision 13).
- `boto3` becomes a backend dependency.
- The in-process guard against a double start holds only while one process serves all requests (reserved concurrency of 1).

### Neutral

- `POST /api/v1/denoise` stays for local and Docker use.
- Results are still served by the function, so downloads are unchanged.

## Open Questions

- How long the function's role sessions last, and so how often a grant expires earlier than `UPLOAD_GRANT_SECONDS`. The documentation says a grant ends with the session; the session length on Lambda was not found in the pages read.
- How quickly S3 removes objects after a lifecycle expiry.
- Whether to add an S3 storage alarm. Bucket size metrics are not set up, and the budget email is the only signal today.
- Download grants for results, and a `JobStore` shared between environments, remain for a later record (ADR 009, Stage 2).

## Alternatives Considered

| Alternative | Why not chosen here |
|-------------|---------------------|
| Presigned PUT | The pages read give no way to limit its size. |
| Grant methods on `FileStore` | `FILE_STORE` selects one adapter for results; this change moves only uploads, so results would sit in a half-local adapter. A separate port keeps each setting to one place. |
| A server-side registry of grants | Lost when Lambda replaces the environment, and not needed when the grant carries its state in metadata. |
| The kill switch also revokes S3 access | Needs permission to change a bucket policy or the role's policy, which the switch does not have today; the 5-minute grant expiry bounds the same gap. |
| Shrinking files in the browser to fit 4 MiB | Five minutes at 16 kHz mono 16-bit is 9.6 MB uncompressed, so it would need a lossy encode before denoising. |
| Moving the backend to a host without the 6 MB request limit | Undoes the stage 1 deployment for one limit. |

## References

- ADR 009, decisions 7, 8 and 13, and "Stage 2".
- ADR 010, sections 1 and 3, Security and Open Questions.
- Amazon S3 Developer Guide, "Browser-Based Uploads Using POST": https://docs.aws.amazon.com/AmazonS3/latest/developerguide/HTTPPOSTForms.html
- Amazon S3 User Guide, "Download and upload objects with presigned URLs": https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-presigned-url.html
- boto3, `generate_presigned_post` and `head_object`: https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3/client/generate_presigned_post.html and https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3/client/head_object.html
- AWS Lambda Developer Guide, "Configure ephemeral storage": https://docs.aws.amazon.com/lambda/latest/dg/configuration-ephemeral-storage.html
- S3 price list for `us-east-1`: https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonS3/current/us-east-1/index.json
