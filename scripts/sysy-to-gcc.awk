function trim(s) {
  sub(/^[[:space:]]+/, "", s)
  sub(/[[:space:]]+$/, "", s)
  return s
}

function convert_const_int(line, indent, rest, parts, out, i, item, name, value) {
  if (line !~ /^[[:space:]]*const[[:space:]]+int[[:space:]]+.*;[[:space:]]*$/) {
    return 0
  }

  indent = line
  sub(/const[[:space:]]+int.*/, "", indent)

  rest = line
  sub(/^[[:space:]]*const[[:space:]]+int[[:space:]]+/, "", rest)
  sub(/;[[:space:]]*$/, "", rest)

  if (rest ~ /[\[\]\{\}]/) {
    return 0
  }

  split(rest, parts, ",")
  out = indent "enum { "
  for (i = 1; i in parts; i++) {
    item = trim(parts[i])
    if (item !~ /^[A-Za-z_][A-Za-z0-9_]*[[:space:]]*=[[:space:]]*[-+]?(0[xX][0-9A-Fa-f]+|[0-9]+)$/) {
      return 0
    }
    name = item
    sub(/[[:space:]]*=.*/, "", name)
    name = trim(name)
    value = item
    sub(/^[^=]*=[[:space:]]*/, "", value)
    value = trim(value)
    if (i > 1) {
      out = out ", "
    }
    out = out name " = " value
  }
  out = out " };"
  print out
  return 1
}

{
  sub(/\r$/, "")
  if (!convert_const_int($0)) {
    print
  }
}
