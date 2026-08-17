    .section .text
    .globl _start
    .type _start, @function
_start:
    li a0, 0
    li a1, 0
    call main
    call starlight_csmith_result

    la t0, .Lstarlight_completion
    sw a0, 16(t0)
    slli t1, a0, 32
    srli t1, t1, 32
    li t2, 0x9e3779b97f4a7c15
    xor t1, t1, t2
    sd t1, 24(t0)

    li a0, 1
    mv a1, t0
    li a2, 40
    li a7, 64
    ecall
    li t0, 40
    bne a0, t0, .Lwrite_failed

    li a0, 0
    li a7, 93
    ecall

.Lwrite_failed:
    li a0, 125
    li a7, 93
    ecall
    .size _start, .-_start

    .section .data
    .balign 8
.Lstarlight_completion:
    .ascii "STLRUN1\0"
    .word 1
    .word 0
    .dword 0
    .dword 0
    .ascii "COMPLETE"
