PY = .venv/bin/python
SWIFT_ARGS = --package-path native --scratch-path .build/native --build-system native
CLIENT = .build/native/debug/SkydiveClient

-include local.mk
export SKYDIVE_TIMEOUT
export FREEDIVE_URL FREEDIVE_VISION

.PHONY: live preview setup test demo client doctor check pointer-test probe gpu-probe motion
.DEFAULT_GOAL := demo
demo: .venv/.installed .build/fixture
	$(PY) -m tests.demo

live: setup
	$(PY) -m transport.client --execute

preview: setup
	$(PY) -m transport.client

probe: setup
	$(PY) -m tests.ws_probe

gpu-probe: .venv/.installed
	$(PY) -m tests.ws_gpu_probe

motion: .venv/.installed
	$(PY) -m tests.ws_motion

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
