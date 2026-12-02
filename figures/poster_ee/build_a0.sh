#!/usr/bin/env bash
# poster_a0.html (종합설계 포스터 양식, A0) -> PDF + 100-dpi JPG preview
cd "$(dirname "$0")"
google-chrome --headless=new --no-pdf-header-footer --print-to-pdf="$PWD/전자공학과_졸업논문_포스터_A0.pdf" "file://$PWD/poster_a0.html" 2>/dev/null
pdfinfo 전자공학과_졸업논문_포스터_A0.pdf | grep -E "Pages|Page size"
pdftoppm -jpeg -jpegopt quality=92 -r 100 -singlefile 전자공학과_졸업논문_포스터_A0.pdf 전자공학과_졸업논문_포스터_A0_미리보기 2>/dev/null
