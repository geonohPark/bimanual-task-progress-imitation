#!/usr/bin/env bash
# poster.html -> 전자공학과_졸업논문_포스터.pdf (+ 150-dpi JPG preview)
cd "$(dirname "$0")"
google-chrome --headless=new --no-pdf-header-footer --print-to-pdf="$PWD/전자공학과_졸업논문_포스터.pdf" "file://$PWD/poster.html" 2>/dev/null
pdfinfo 전자공학과_졸업논문_포스터.pdf | grep -E "Pages|Page size"
pdftoppm -jpeg -jpegopt quality=92 -r 150 -singlefile 전자공학과_졸업논문_포스터.pdf 전자공학과_졸업논문_포스터_미리보기
