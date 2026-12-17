PY = .venv/bin/python
SWIFT_ARGS = --package-path native --scratch-path .build/native --build-system native
CLIENT = .build/native/debug/SkydiveClient

-include local.mk
export SKYDIVE_BASE_URL SKYDIVE_MODEL SKYDIVE_API_KEY_ENV SKYDIVE_TIMEOUT
export FREEDIVE_URL FREEDIVE_TOKEN_FILE

.PHONY: live preview setup test demo client doctor check pointer-test rtc-probe rtc-server rtc-tunnel
.DEFAULT_GOAL := demo
demo: .venv/.installed .build/fixture
	$(PY) -m tests.demo

live: setup
	$(PY) -m rtc.client --execute

preview: setup
	$(PY) -m rtc.client

rtc-server: .venv/.installed
	$(PY) -m server

FREEDIVE_SSH_PORT ?= 22
rtc-tunnel:
	@test -n "$(FREEDIVE_SSH)" || { echo "Set FREEDIVE_SSH=user@host"; exit 1; }
	ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -p "$(FREEDIVE_SSH_PORT)" \
		-L 127.0.0.1:8100:127.0.0.1:8100 -L 127.0.0.1:3478:127.0.0.1:3478 "$(FREEDIVE_SSH)"

rtc-probe: setup
	$(PY) -m rtc.client --fixture --timeout 40 --turns 6 --task 'Click the center of the blue display exactly once. Then report both colors in display order. The cards stay the same color when clicked.'

setup: .venv/.installed client

.venv/.installed: requirements.txt
	test -x $(PY) || uv venv --python 3.13 .venv
	uv pip install --python $(PY) -r requirements.txt
	touch $@

.build/fixture: native/Fixture.swift
	mkdir -p .build
	swiftc -module-cache-path .build/fixture-cache $< -o $@

.build/fixture-guard: tests/FixtureGuard.swift
	mkdir -p .build
	swiftc -module-cache-path .build/fixture-cache $< -o $@

test: .venv/.installed
	$(PY) -m unittest discover -s tests -v

client: $(CLIENT)
$(CLIENT): native/Package.swift $(wildcard native/Client/*.swift)
	swift build $(SWIFT_ARGS) --product SkydiveClient

doctor: client
	$(CLIENT) doctor

# Command Line Tools installs swift-testing outside the default search path.
CLT := $(shell xcode-select -p 2>/dev/null)/Library/Developer
ifneq ($(wildcard $(CLT)/Frameworks/Testing.framework),)
TEST_FLAGS = -Xswiftc -F -Xswiftc "$(CLT)/Frameworks" -Xlinker -rpath -Xlinker "$(CLT)/Frameworks" -Xlinker -rpath -Xlinker "$(CLT)/usr/lib"
endif

pointer-test: client
	swift test $(SWIFT_ARGS) $(TEST_FLAGS)

check: setup test demo pointer-test
	$(PY) -m tests.native_check
