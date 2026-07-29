#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'USAGE'
usage: scripts/bench-hotspots.sh [--limit N] [--include-failures] <summary.tsv>...

Ranks GCC benchmark PASS cases by score, lowest score first, and appends
simple assembly-size and instruction-mix metrics. It reads existing artifacts
only; it does not compile or run QEMU. If a summary contains repeated rows for
the same suite/baseline/case, the latest row wins. Both current
baseline-prefixed summaries and older single-baseline summaries are accepted.

options:
  --limit N            number of rows to print, default 20; 0 means no limit
  --include-failures   include non-PASS rows after scored PASS rows
  -h, --help           show this help
USAGE
}

limit=20
include_failures=0
summaries=()

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --limit)
      if [[ "$#" -lt 2 ]]; then
        echo "--limit requires a value" >&2
        exit 2
      fi
      limit="$2"
      shift 2
      ;;
    --include-failures)
      include_failures=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      summaries+=("$@")
      break
      ;;
    -*)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      summaries+=("$1")
      shift
      ;;
  esac
done

if [[ "${#summaries[@]}" -eq 0 ]]; then
  usage >&2
  exit 2
fi

if ! [[ "$limit" =~ ^[0-9]+$ ]]; then
  echo "--limit must be a non-negative integer" >&2
  exit 2
fi

resolve_path() {
  local path="$1"
  if [[ "$path" == /w/* ]]; then
    printf '%s/%s\n' "$ROOT" "${path#/w/}"
  elif [[ "$path" == /* ]]; then
    printf '%s\n' "$path"
  else
    printf '%s/%s\n' "$ROOT" "$path"
  fi
}

asm_metrics() {
  local asm_path="$1"
  if [[ ! -f "$asm_path" ]]; then
    printf 'NA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\n'
    return
  fi

  awk '
    function trim(s) {
      gsub(/^[ \t]+|[ \t]+$/, "", s)
      return s
    }

    {
      line = $0
      sub(/#.*/, "", line)
      line = trim(line)

      if (line == "") {
        next
      }

      if (line ~ /^[^ \t]+:/) {
        sub(/^[^ \t]+:[ \t]*/, "", line)
        line = trim(line)
        if (line == "") {
          next
        }
      }

      if (line ~ /^\./) {
        next
      }

      split(line, parts, /[ \t,]+/)
      op = parts[1]
      instr++

      if (op ~ /^(lb|lbu|lh|lhu|lw|lwu|ld|flw|fld)$/) {
        loads++
      } else if (op ~ /^(sb|sh|sw|sd|fsw|fsd)$/) {
        stores++
      }

      if (line ~ /\((sp|s0)\)/) {
        frame_refs++
      }
      if (op == "addi" && line ~ /sp[ \t]*,[ \t]*sp[ \t]*,/) {
        sp_adjust++
      }
      if (op ~ /^(div|divu|divw|divuw|rem|remu|remw|remuw)$/) {
        divrem++
      }
      if (op ~ /^(mul|mulh|mulhu|mulhsu|mulw)$/) {
        mul++
      }
      if (op == "call") {
        calls++
      }
      if (op ~ /^(beq|bne|blt|bge|bltu|bgeu|j|jr|jal|jalr|ret|tail)$/) {
        branches++
      }
      if (op ~ /^(mv|fmv\.s|fmv\.w\.x|fmv\.x\.w|fsgnj\.s|fsgnj\.d)$/) {
        moves++
      }
      if (op == "li") {
        li++
      }
      if (op ~ /^(la|lla)$/) {
        la++
      }
    }

    END {
      printf "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", \
        NR, instr + 0, loads + 0, stores + 0, frame_refs + 0, \
        sp_adjust + 0, divrem + 0, mul + 0, calls + 0, \
        branches + 0, moves + 0, li + la + 0
    }
  ' "$asm_path"
}

ratio() {
  local left="$1"
  local right="$2"
  awk -v left="$left" -v right="$right" 'BEGIN {
    if (left !~ /^[0-9]+([.][0-9]+)?$/ || right !~ /^[0-9]+([.][0-9]+)?$/ || right + 0 <= 0) {
      print "NA"
    } else {
      printf "%.3f", left / right
    }
  }'
}

slowdown() {
  local gcc_sec="$1"
  local starlight_sec="$2"
  awk -v gcc_sec="$gcc_sec" -v starlight_sec="$starlight_sec" 'BEGIN {
    if (gcc_sec !~ /^[0-9]+([.][0-9]+)?$/ || starlight_sec !~ /^[0-9]+([.][0-9]+)?$/ || gcc_sec + 0 <= 0) {
      print "NA"
    } else {
      printf "%.3f", starlight_sec / gcc_sec
    }
  }'
}

is_number() {
  [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]]
}

tmp="$(mktemp)"
sorted_tmp="$(mktemp)"
dedup_tmp="$(mktemp)"
trap 'rm -f "$tmp" "$sorted_tmp" "$dedup_tmp"' EXIT

for summary in "${summaries[@]}"; do
  summary_path="$(resolve_path "$summary")"
  if [[ ! -f "$summary_path" ]]; then
    echo "missing summary: $summary" >&2
    exit 2
  fi

  suite="$(basename "$(dirname "$summary_path")")"

  while IFS=$'\t' read -r col1 col2 col3 col4 col5 col6 col7 col8 col9 col10 col11 col12; do
    baseline="default"
    if [[ "$col1" == "baseline" && "$col2" == "case" ]]; then
      continue
    fi

    if [[ "$col1" == -* ]]; then
      baseline="$col1"
      case_name="$col2"
      status="$col3"
      gcc_sec="$col4"
      starlight_sec="$col5"
      gcc_spread="$col6"
      starlight_spread="$col7"
      score="$col8"
      gcc_asm="$col9"
      starlight_asm="$col10"
      diff_file="$col11"
    else
      case_name="$col1"
      status="$col2"
      gcc_sec="$col3"
      starlight_sec="$col4"
      gcc_spread="$col5"
      starlight_spread="$col6"
      score="$col7"
      gcc_asm="$col8"
      starlight_asm="$col9"
      diff_file="$col10"
    fi

    if [[ "$case_name" == "case" || "$case_name" == "AVERAGE" || "$case_name" == "TOTAL" || "$case_name" == "SUMMARY" || -z "$case_name" ]]; then
      continue
    fi

    if [[ "$status" != "PASS" && "$include_failures" -eq 0 ]]; then
      continue
    fi

    gcc_asm_path="$(resolve_path "$gcc_asm")"
    starlight_asm_path="$(resolve_path "$starlight_asm")"
    IFS=$'\t' read -r s_lines s_instr s_loads s_stores s_frame_refs s_sp_adjust s_divrem s_mul s_calls s_branches s_moves s_pseudo < <(asm_metrics "$starlight_asm_path")
    IFS=$'\t' read -r g_lines g_instr g_loads g_stores g_frame_refs g_sp_adjust g_divrem g_mul g_calls g_branches g_moves g_pseudo < <(asm_metrics "$gcc_asm_path")

    line_ratio="$(ratio "$s_lines" "$g_lines")"
    instr_ratio="$(ratio "$s_instr" "$g_instr")"
    case_slowdown="$(slowdown "$gcc_sec" "$starlight_sec")"

    if [[ "$status" == "PASS" ]] && is_number "$score"; then
      sort_key="$(awk -v score="$score" 'BEGIN { printf "%020.9f", score }')"
    else
      sort_key="999999999999.000000000"
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$sort_key" "$suite" "$baseline" "$case_name" "$status" "$score" "$case_slowdown" \
      "$gcc_sec" "$starlight_sec" "$gcc_spread" "$starlight_spread" \
      "$line_ratio" "$instr_ratio" "$s_lines" "$g_lines" "$s_instr" "$g_instr" \
      "$s_loads" "$s_stores" "$s_frame_refs" "$s_sp_adjust" "$s_divrem" "$s_mul" \
      "$s_calls" "$s_branches" "$s_moves" "$s_pseudo" "$starlight_asm" "$gcc_asm" "$diff_file" \
      >>"$tmp"
  done <"$summary_path"
done

printf 'suite\tbaseline\tcase\tstatus\tscore\tslowdown\tgcc_sec\tstarlight_sec\tgcc_spread_pct\tstarlight_spread_pct\tasm_line_ratio\tinstr_ratio\tstarlight_lines\tgcc_lines\tstarlight_instr\tgcc_instr\tstarlight_loads\tstarlight_stores\tstarlight_frame_refs\tstarlight_sp_adjust\tstarlight_divrem\tstarlight_mul\tstarlight_calls\tstarlight_branches\tstarlight_moves\tstarlight_li_la\tstarlight_asm\tgcc_asm\tdiff\n'

awk -F '\t' '
  {
    key = $2 "\t" $3 "\t" $4
    rows[key] = $0
  }

  END {
    for (key in rows) {
      print rows[key]
    }
  }
' "$tmp" >"$dedup_tmp"

sort -t $'\t' -k1,1n "$dedup_tmp" >"$sorted_tmp"
awk -F '\t' -v OFS='\t' -v limit="$limit" '
  limit != 0 && NR > limit {
    exit
  }

  {
    $1 = ""
    sub(/^\t/, "")
    print
  }
' "$sorted_tmp"
