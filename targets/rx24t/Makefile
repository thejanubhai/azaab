# RX24T cross-compile bridge for the current AZAAB C99 backend.
# Emits a relocatable object only; it does NOT link firmware.
# RX_CPU_FLAGS must be verified for the exact installed RX toolchain.

AZAAB ?= azaab
RX_CC ?= rx-elf-gcc
RX_OBJDUMP ?= rx-elf-objdump
RX_NM ?= rx-elf-nm
SOURCE ?= ../../examples/rx24t_thermostat.azb
BUILD_DIR ?= build
NAME ?= $(basename $(notdir $(SOURCE)))
C_SOURCE := $(BUILD_DIR)/$(NAME).c
OBJECT := $(BUILD_DIR)/$(NAME).o
ABI_OBJECT := $(BUILD_DIR)/abi_probe.o
RX_CPU_FLAGS ?=
CFLAGS ?= -std=c99 -Os -ffreestanding -fno-common -fno-builtin
INCLUDES ?=

.PHONY: all compile inspect abi-probe inspect-abi clean check-config
all: compile

check-config:
	@test -n "$(RX_CPU_FLAGS)" || (echo "ERROR: set RX_CPU_FLAGS for verified RX24T/RXv2 toolchain"; exit 2)
	@command -v "$(AZAAB)" >/dev/null || (echo "ERROR: azaab compiler not found: $(AZAAB)"; exit 2)
	@command -v "$(RX_CC)" >/dev/null || (echo "ERROR: RX compiler not found: $(RX_CC)"; exit 2)

$(BUILD_DIR):
	mkdir -p "$(BUILD_DIR)"

$(C_SOURCE): $(SOURCE) | $(BUILD_DIR)
	$(AZAAB) build "$(SOURCE)" --target rx24t -o "$@"

compile: check-config $(OBJECT)

$(OBJECT): $(C_SOURCE)
	$(RX_CC) $(RX_CPU_FLAGS) $(CFLAGS) $(INCLUDES) -c "$<" -o "$@"
	@echo "Object emitted: $@"
	@echo "Unresolved symbols (expected until startup/HAL/runtime are linked):"
	-$(RX_NM) -u "$@"

inspect: $(OBJECT)
	$(RX_OBJDUMP) -dr "$<"

abi-probe: check-config $(ABI_OBJECT)

$(ABI_OBJECT): abi_probe.c | $(BUILD_DIR)
	$(RX_CC) $(RX_CPU_FLAGS) $(CFLAGS) -O0 -c "$<" -o "$@"

inspect-abi: abi-probe
	$(RX_OBJDUMP) -dr "$(ABI_OBJECT)"

clean:
	rm -rf "$(BUILD_DIR)"
