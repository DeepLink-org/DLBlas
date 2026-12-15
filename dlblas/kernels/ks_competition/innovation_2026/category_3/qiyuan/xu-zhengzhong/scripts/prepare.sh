#!/usr/bin/env bash
set -euo pipefail

submission_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
base=97e32090df847db75f1dc48372b57594517b429d
expected_tree=c783e97e223a5f0c55763752fdf9d35ccbd0ff21

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ $# -lt 1 || $# -gt 2 || -z ${1-} ]]; then
    fail '用法：bash scripts/prepare.sh <新的 ntops 工作目录> [ntops 仓库路径或 URL]'
fi

source_repo="${2:-https://github.com/xu-zhengzhong/ntops.git}"
if [[ -d ${source_repo} ]]; then
    source_repo="$(cd -- "${source_repo}" && pwd -P)"
fi

mkdir -- "$1" || fail "请指定父目录已存在的新目录：$1"
work_dir="$(cd -- "$1" && pwd -P)"

git init --quiet --template= "${work_dir}"
git -C "${work_dir}" config --local core.autocrlf false
git -C "${work_dir}" fetch --quiet --no-tags --depth=1 -- "${source_repo}" "${base}"
[[ $(git -C "${work_dir}" rev-parse FETCH_HEAD) == "${base}" ]] || fail 'ntops 基线提交不匹配'
git -C "${work_dir}" switch --quiet --detach FETCH_HEAD
git -C "${work_dir}" apply --index --whitespace=nowarn "${submission_dir}/ntops.patch"

actual_tree="$(git -C "${work_dir}" write-tree)"
[[ ${actual_tree} == "${expected_tree}" ]] || fail "ntops 源码树不匹配（期望 ${expected_tree}，实际 ${actual_tree}）"
git -C "${work_dir}" diff-files --quiet || fail '工作区与已校验的索引不一致'
printf 'ntops 源码目录 %s\nntops 源码树 %s\n' "${work_dir}" "${actual_tree}"
