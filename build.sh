#!/bin/sh
# Builds the .oudep archive OpenUtau installs: a zip whose root holds oudep.yaml.
# Entries must be relative to the package root, without a leading "./", because the
# installer looks for the plain key "oudep.yaml".
set -e
cd "$(dirname "$0")"

VERSION=$(sed -n 's/^version: *//p' vocal-remover/oudep.yaml | head -1)
OUT="dist/vocal-remover-${VERSION}.oudep"
mkdir -p dist
rm -f "$OUT"

# Model weights are already compressed, so store them; only the text files are deflated.
(cd vocal-remover && zip -q -9 "../$OUT" oudep.yaml stem-separator.yaml README.txt requirements.txt scripts/separate.py)
(cd vocal-remover && zip -q -0 "../$OUT" models/Kim_Vocal_2.onnx models/UVR-MDX-NET-Inst_HQ_4.onnx models/mdx_model_data.json models/vr_model_data.json models/download_checks.json)

echo "built $OUT"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$OUT"
else
  shasum -a 256 "$OUT"
fi
