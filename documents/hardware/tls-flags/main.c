// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
  uint64_t value, flags;
} Result;

#define SAVE_FLAGS                                                             \
  "leaq -128(%%rsp), %%rsp\n\tpushfq\n\tpopq %[flags]\n\tleaq 128(%%rsp), "    \
  "%%rsp\n\t"
#define SEED_FLAGS "movabsq $0x7fffffffffffffff, %%r11\n\taddq $1, %%r11\n\t"
#define PROBE(name, instruction, reg, offset)                                  \
  static Result name(uint64_t input) {                                         \
    Result result;                                                             \
    __asm__ volatile(                                                          \
        SEED_FLAGS "movq %[input], %%" reg "\n\t" instruction "q %%fs:" offset \
                   ", %%" reg "\n\t"                                           \
                   "movq %%" reg ", %[value]\n\t" SAVE_FLAGS                   \
        : [value] "=&r"(result.value), [flags] "=&r"(result.flags)             \
        : [input] "r"(input)                                                   \
        : reg, "r11", "cc", "memory");                                         \
    return result;                                                             \
  }
#define PAIR(reg, offset)                                                      \
  PROBE(cmp_##reg##offset, "cmp", #reg, #offset)                               \
  PROBE(xor_##reg##offset, "xor", #reg, #offset)
PAIR(rax, 0)
PAIR(rax, 40)
PAIR(rbx, 0)
PAIR(rbx, 40)
PAIR(r9, 0)
PAIR(r9, 40)
PAIR(r10, 0)
PAIR(r10, 40)

static Result Reference(uint64_t input, uint64_t source, int exclusive_or) {
  Result result = {.value = input};
  if (exclusive_or) {
    __asm__ volatile(SEED_FLAGS "xorq %[source], %[value]\n\t" SAVE_FLAGS
                     : [value] "+&r"(result.value), [flags] "=&r"(result.flags)
                     : [source] "r"(source)
                     : "r11", "cc", "memory");
  } else {
    __asm__ volatile(SEED_FLAGS "cmpq %[source], %[value]\n\t" SAVE_FLAGS
                     : [value] "+&r"(result.value), [flags] "=&r"(result.flags)
                     : [source] "r"(source)
                     : "r11", "cc", "memory");
  }
  return result;
}

int main(void) {
  uint64_t self, canary;
  __asm__ volatile("movq %%fs:0, %0\n\tmovq %%fs:40, %1"
                   : "=r"(self), "=r"(canary));
  struct Case {
    Result (*execute)(uint64_t);
    unsigned offset, exclusive_or;
  } cases[] = {
#define CASES(reg, offset)                                                     \
  {cmp_##reg##offset, offset, 0}, {xor_##reg##offset, offset, 1},
      CASES(rax, 0) CASES(rax, 40) CASES(rbx, 0) CASES(rbx, 40) CASES(r9, 0)
          CASES(r9, 40) CASES(r10, 0) CASES(r10, 40)};
  unsigned passed = 0, failed = 0;
  for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    const uint64_t source = cases[i].offset ? canary : self;
    const uint64_t values[] = {0, source, source ^ 1, ~source};
    for (unsigned j = 0; j < 4; ++j) {
      const Result actual = cases[i].execute(values[j]);
      const Result expected =
          Reference(values[j], source, cases[i].exclusive_or);
      const uint64_t mask = cases[i].exclusive_or ? 0x8c5 : 0x8d5;
      if (actual.value == expected.value &&
          !((actual.flags ^ expected.flags) & mask)) {
        ++passed;
      } else {
        ++failed;
        printf("TLS_FLAGS_FAIL case=%u input=%u value=%" PRIx64
               " expected=%" PRIx64 " flags=%" PRIx64 " expected_flags=%" PRIx64
               "\n",
               i, j, actual.value, expected.value, actual.flags & mask,
               expected.flags & mask);
      }
    }
  }
  printf("TLS_FLAGS_RESULT passed=%u failed=%u\n", passed, failed);
  return failed ? 1 : 0;
}
