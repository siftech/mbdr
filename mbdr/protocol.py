"""Wire protocol for the streaming embedding service.

Shared by server and client. Keep this file byte-identical in both places;
it is the single source of truth for framing.

Response body is a sequence of frames over HTTP chunked transfer encoding.

    frame_header := <uint32 batch_index><uint32 count>   (little-endian, 8 bytes)

    count == 0            -> clean end of stream. No payload follows.
    count == ERROR_COUNT  -> error. Followed by <uint32 nbytes> then a UTF-8
                             message of that length. The stream ends here and
                             any vectors already received should be discarded.
    otherwise             -> followed by exactly count * dim * itemsize bytes,
                             C-ordered float rows.

`dim` and the payload dtype are constant for the whole response and are
declared in the response headers (see HDR_* below), so the client can
preallocate before reading any frame.

Rationale for the terminal frame: the response status is committed at 200
before any embedding work happens, so a mid-stream failure cannot be signalled
by status code. Without an explicit end-of-stream marker a truncated stream is
indistinguishable from a complete one.
"""

import struct

FRAME_HEADER = struct.Struct("<II")  # batch_index, count
ERROR_LENGTH = struct.Struct("<I")  # nbytes of UTF-8 error message

ERROR_COUNT = 0xFFFFFFFF
END_COUNT = 0

# Response headers. Values are strings.
HDR_DIM = "X-Embed-Dim"  # e.g. "768"
HDR_DTYPE = "X-Embed-Dtype"  # "float32" | "float16"
HDR_COUNT = "X-Embed-Count"  # total rows the client should expect
HDR_NORMALIZED = "X-Embed-Normalized"  # "true" | "false"
HDR_MODEL = "X-Embed-Model"  # model identifier, for index provenance
HDR_PROMPT = "X-Embed-Prompt"  # exact prefix applied, for conformance checks

CONTENT_TYPE = "application/octet-stream"

SUPPORTED_DTYPES = ("float32", "float16")
