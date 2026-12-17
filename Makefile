# The desktop agent uses the pinned Freefall client. The test window is separate.
PY = .venv/bin/python
FREEFALL = .build/freefall
REV = e369e3ecf6733df6e6de389d2050f487c8f361cf
CLIENT = $(FREEFALL)/app/.build/debug/freefall-client

-include local.mk
export SKYDIVE_BASE_URL SKYDIVE_MODEL SKYDIVE_API_KEY_ENV SKYDIVE_FOREGROUND SKYDIVE_TIMEOUT

.PHONY: live preview setup test demo cursor-demo client doctor check pointer-test
.DEFAULT_GOAL := demo
demo: .venv/.installed .build/fixture
	$(PY) -m tests.demo

live: setup
	$(PY) -m agent --execute

preview: setup
	$(PY) -m agent

cursor-demo: setup
	$(PY) -m tests.native_check --cursor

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

NATIVE_SOURCES = native/DesktopObservation.swift native/WindowStream.swift native/DesktopAccess.swift native/ControlHost.swift native/SyntheticFocus.swift

$(FREEFALL)/.patched: native/freefall.patch Makefile
	mkdir -p .build
	@if ! test -d $(FREEFALL)/.git; then \
		git clone --filter=blob:none --no-checkout https://github.com/walidboulanouar/freefall.git $(FREEFALL); \
	fi
	git -C $(FREEFALL) archive $(REV) app | tar -x -C $(FREEFALL)
	git -C $(FREEFALL) apply "$(CURDIR)/native/freefall.patch"
	touch $@

$(CLIENT): $(FREEFALL)/.patched $(NATIVE_SOURCES)
	cp $(NATIVE_SOURCES) $(FREEFALL)/app/Sources/FreefallClient/
	swift build --package-path $(FREEFALL)/app --build-system native --product freefall-client -c debug

doctor: client
	$(CLIENT) doctor

pointer-test: client
	cp tests/PointerTests.swift $(FREEFALL)/app/Tests/FreefallClientTests/
	sh $(FREEFALL)/app/scripts/test.sh --build-system native --filter PointerTests

check: setup test demo pointer-test
	$(PY) -m tests.native_check
