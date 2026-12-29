.intel_syntax noprefix
.text

# Catch funclet for int exception: rcx = pRN, rdx = establisher_frame (= rbp - 0x40)
.globl fh4_catch
.def fh4_catch; .scl 2; .type 32; .endef
.p2align 4
fh4_catch:
    push rbp
    sub rsp, 0x20
    lea rbp, [rdx + 0x40]
    mov eax, dword ptr [rbp - 4]
    mov dword ptr [rbp - 0x14], eax
    lea rax, [rip + fh4_cont]
    add rsp, 0x20
    pop rbp
    ret

.globl _start
.def _start; .scl 2; .type 32; .endef
.p2align 4
_start:
.seh_proc _start
.seh_handler __CxxFrameHandler4, @unwind, @except
    push rbp
    .seh_pushreg rbp
    sub rsp, 0x40
    .seh_stackalloc 0x40
    lea rbp, [rsp + 0x40]
    .seh_setframe rbp, 0x40
    .seh_endprologue
    mov dword ptr [rbp - 0x14], 0
    mov dword ptr [rbp - 0x18], 42
.Ltry_begin:
    lea rcx, [rbp - 0x18]
    lea rdx, [rip + _TI1H]
    call _CxxThrowException
    nop
.Ltry_end:
.globl fh4_cont
fh4_cont:
    mov eax, dword ptr [rbp - 0x14]
    cmp eax, 42
    jne .Lfail
    xor eax, eax
    jmp .Ldone
.Lfail:
    mov eax, 10
.Ldone:
    add rsp, 0x40
    pop rbp
    ret
.seh_handlerdata
    .long fh4_funcinfo@IMGREL
.text
.seh_endproc

.section .xdata,"dr"
.p2align 2
fh4_funcinfo:
    # FuncInfo4: header = 0x18 (UnwindMap=1 | TryBlockMap=1)
    .byte 0x18
    .long fh4_unwindmap@IMGREL
    .long fh4_tryblockmap@IMGREL
    .long fh4_ip2state@IMGREL

fh4_unwindmap:
    # numEntries = 1 -> 1 << 1 = 0x02 (gives maxState = 1 so state 0 < maxState)
    .byte 0x02
    # nextOffsetAndType = 0 (nextOffset = 0, type = 0 NoUW)
    .byte 0x00

fh4_tryblockmap:
    # numTryBlocks = 1 -> 1 << 1 = 0x02
    .byte 0x02
    # tryLow = 0 (0x00), tryHigh = 0 (0x00), catchHigh = 1 (0x02)
    .byte 0x00
    .byte 0x00
    .byte 0x02
    .long fh4_handlermap@IMGREL

fh4_handlermap:
    # numHandlers = 1 -> 0x02
    .byte 0x02
    # header: dispType(0x02) | dispCatchObj(0x04) | contIsRVA(0x08) | contAddr=1(0x10) = 0x1e
    .byte 0x1e
    .long _R0H@IMGREL
    # dispCatchObj = 0x3c (= rbp - 4 - est) -> 0x3c << 1 = 0x78
    .byte 0x78
    .long fh4_catch@IMGREL
    .long fh4_cont@IMGREL

fh4_ip2state:
    # numEntries = 3 -> 3 << 1 = 0x06
    .byte 0x06
    # entry 0: delta=0 (0x00), state=-1 -> encoded 0 (0x00)
    .byte 0x00
    .byte 0x00
    # entry 1: delta = .Ltry_begin - _start, state = 0 (encoded (0+1)<<1 = 0x02)
    .byte ((.Ltry_begin - _start) << 1)
    .byte 0x02
    # entry 2: delta = .Ltry_end - .Ltry_begin, state = -1 (0x00)
    .byte ((.Ltry_end - .Ltry_begin) << 1)
    .byte 0x00

.section .rdata,"dr"
.p2align 3
_TI1H:
    .long 0
    .long 0
    .long 0
    .long _CTA1H@IMGREL
_CTA1H:
    .long 1
    .long _CT_int@IMGREL
_CT_int:
    .long 0x01 # CT_IsSimpleType
    .long _R0H@IMGREL
    .long 0
    .long -1
    .long 0
    .long 4
    .long 0

.section .data,"dw"
.p2align 3
_R0H:
    .quad 0
    .quad 0
    .asciz ".H"
