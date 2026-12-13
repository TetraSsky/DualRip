//! Tests of the ARM word helpers and the likeness ratio used by the locator.

use crate::lle::decode::{arm_first_reg, arm_imm, arm_token};
use crate::lle3ds::locate::ratio;

#[test]
fn arm_words_take_the_locator_shapes() {
    let cases: &[(u32, &str, Option<u32>, Option<u32>)] = &[
        (0xe59d100c, "ldr r1,[r13,#]", Some(1), Some(12)),
        (0xe2850004, "add r0,r5,#", Some(0), Some(4)),
        (0xe3a01001, "mov r1,#", Some(1), Some(1)),
        (0xe1c890b0, "strh r9,[r8,#]", None, Some(0)),
        (0x01a0000a, "moveq r0,r10", Some(0), None),
        (0xe599c000, "ldr r12,[r9,#]", Some(12), Some(0)),
        (0xe28d3010, "add r3,r13,#", Some(3), Some(16)),
        (0xeb053989, "bl #", None, None),
        (0x15900034, "ldrne r0,[r0,#]", Some(0), Some(52)),
        (0x0a000003, "beq #", None, None),
        (0xebf2a3b4, "bl #", None, None),
        (0xe59f0018, "ldr r0,[r15,#]", Some(0), Some(24)),
        (0xe59f1108, "ldr r1,[r15,#]", Some(1), Some(264)),
        (0xeeb00a48, "cdp.b.1.10", None, None),
        (0xe3500000, "cmp r0,#", None, Some(0)),
        (0xebf894bb, "bl #", None, None),
        (0xea06a68c, "b #", None, None),
        (0xe59f0064, "ldr r0,[r15,#]", Some(0), Some(100)),
        (0xe592200c, "ldr r2,[r2,#]", Some(2), Some(12)),
        (0xe584303c, "str r3,[r4,#]", None, Some(60)),
        (0xe92d4070, "push r4,r5,r6,r14", None, None),
        (0xebf4836b, "bl #", None, None),
        (0xe5911034, "ldr r1,[r1,#]", Some(1), Some(52)),
        (0xe28000dc, "add r0,r0,#", Some(0), Some(220)),
        (0x0000ffff, "strdeq r15,[r0],r15", None, None),
        (0xeb05e53d, "bl #", None, None),
        (0x00001c88, "andeq r1,r0,r8 lsl#", Some(1), Some(25)),
        (0xe1a00007, "mov r0,r7", Some(0), None),
        (0xec831a03, "vstmia.10 r3", None, Some(12)),
        (0xe12fff1e, "bx r14", None, None),
        (0xe3530001, "cmp r3,#", None, Some(1)),
        (0xebfe2688, "bl #", None, None),
        (0xe5912000, "ldr r2,[r1,#]", Some(2), Some(0)),
        (0xe8bd8070, "pop r4,r5,r6,r15", None, None),
        (0xe3a01007, "mov r1,#", Some(1), Some(7)),
        (0xe2800f62, "add r0,r0,#", Some(0), Some(392)),
        (0xe3a02000, "mov r2,#", Some(2), Some(0)),
        (0xe3500000, "cmp r0,#", None, Some(0)),
        (0xe5d9102c, "ldrb r1,[r9,#]", Some(1), Some(44)),
        (0xe24dd00c, "sub r13,r13,#", Some(13), Some(12)),
        (0xe92d4030, "push r4,r5,r14", None, None),
        (0xe59f50c0, "ldr r5,[r15,#]", Some(5), Some(192)),
        (0xe1cd20f0, "strd r2,[r13,#]", None, Some(0)),
        (0xe6e70010, "media0e.0 r0,r7,r0", Some(0), None),
        (0xee110f70, "mrc p15,c1,c0,3", None, None),
        (0xed2d8b02, "vpush.11", None, Some(8)),
        (0xf57ff01f, "u57", None, None),
        (0xe12fff1e, "bx r14", None, None),
        (0xe8bd8010, "pop r4,r15", None, None),
        (0xe49d4004, "pop r4", None, Some(4)),
    ];
    for &(w, token, first, imm) in cases {
        assert_eq!(arm_token(w), token, "{w:#010x}");
        assert_eq!(arm_first_reg(w), first, "{w:#010x}");
        assert_eq!(arm_imm(w), imm, "{w:#010x}");
    }
}

#[test]
fn the_likeness_ratio_matches_difflib() {
    assert_eq!(
        ratio(
            &[4, 5, 3, 5, 3, 3, 5, 4, 3, 1, 2, 0, 0, 1, 3, 1, 2, 5, 3, 5, 2, 3, 4, 3, 4, 2, 4, 4, 3, 4, 1, 2, 5, 0, 2],
            &[5, 2, 4, 4, 4, 0, 5, 5, 1, 5, 4, 2, 2, 0, 0]
        ),
        0.32
    );
    assert_eq!(
        ratio(
            &[5, 3, 0, 2, 0, 3, 1, 0, 2, 3, 3, 0, 0, 4, 4, 0, 3, 5, 4, 2, 4, 2, 4, 1, 0, 2, 0, 0, 0, 4, 4, 0, 1, 3, 2],
            &[1, 5, 0, 2, 2, 2, 1, 3, 3, 3, 4, 3, 5, 4, 5, 4, 0, 4, 4, 2, 3]
        ),
        0.35714285714285715
    );
    assert_eq!(
        ratio(
            &[2, 3, 2, 4, 2, 4, 2, 0, 3, 4, 2, 0, 3, 4, 4, 5, 1, 0, 5, 5],
            &[3, 2, 5, 2, 4, 5, 2, 5, 3, 0, 4, 0, 5, 0, 2, 2, 5, 3, 2, 4, 4, 2, 1, 2, 1, 2]
        ),
        0.34782608695652173
    );
    assert_eq!(
        ratio(
            &[4, 2, 2, 3, 0, 0, 4, 5, 5, 1, 2, 4, 1, 5, 2, 1, 2, 1, 5, 3, 5, 5, 0, 0, 4, 2, 2, 5],
            &[3, 1, 0, 2, 5, 5, 1, 4, 3, 2, 1, 0, 0, 4, 1, 2, 4, 1, 2]
        ),
        0.425531914893617
    );
    assert_eq!(
        ratio(
            &[5, 0, 4, 2, 4, 1, 3, 2, 4, 2, 3, 2, 5, 3, 2, 3, 4, 3, 0, 3, 1, 1, 0, 3, 4, 4],
            &[4, 5, 1, 0, 5, 3, 5, 5, 4, 2, 4, 2, 1, 0, 4, 2, 0, 1, 0, 0, 5, 4, 1, 3, 4, 0, 0, 3, 5, 0, 1, 4]
        ),
        0.41379310344827586
    );
    assert_eq!(
        ratio(&[1, 5, 0, 4, 4, 3, 0, 4, 0, 2, 1, 2, 4, 3, 0, 2, 1, 1, 0, 4, 0, 1, 1, 2], &[0, 3, 5, 4, 3, 0, 2, 1, 2, 4, 4, 4, 3]),
        0.4864864864864865
    );
}
