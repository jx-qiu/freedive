# The desktop agent uses the pinned Freefall client. The test window is separate.
PY = .venv/bin/python
FREEFALL = .build/freefall
REV = e369e3ecf6733df6e6de389d2050f487c8f361cf
CLIENT = $(FREEFALL)/app/.build/debug/freefall-client

-include local.mk
export SKYDIVE_BASE_URL SKYDIVE_MODEL SKYDIVE_REASONING SKYDIVE_API_KEY_ENV SKYDIVE_FOREGROUND SKYDIVE_BACKEND

.PHONY: live preview setup test demo cursor-demo client doctor check pointer-test
.DEFAULT_GOAL := demo
demo: .venv/.installed .build/fixture .build/text-point
	$(PY) -m tests.demo

live: setup
	$(PY) -m agent --execute

preview: setup
	$(PY) -m agent

cursor-demo: setup
	$(PY) -m tests.native_check --cursor

setup: .venv/.installed client .build/text-point

.venv/.installed: requirements.txt
	test -x $(PY) || uv venv --python 3.13 .venv
	uv pip install --python $(PY) -r requirements.txt
	touch $@

.build/fixture: native/Fixture.swift
	mkdir -p .build
	swiftc -module-cache-path .build/fixture-cache $< -o $@

.build/text-point: native/TextPoint.swift
	mkdir -p .build
	swiftc -module-cache-path .build/text-cache $< -o $@

test: .venv/.installed
	$(PY) -m unittest discover -s tests -v

client: $(CLIENT)

NATIVE_SOURCES = native/DesktopObservation.swift native/ControlHost.swift

$(CLIENT): native/freefall.patch native/observation.patch $(NATIVE_SOURCES) Makefile
	mkdir -p .build
	@if ! test -d $(FREEFALL)/.git; then \
		git clone --filter=blob:none --no-checkout https://github.com/walidboulanouar/freefall.git $(FREEFALL) && \
		git -C $(FREEFALL) sparse-checkout set app && \
		git -C $(FREEFALL) checkout --detach $(REV); \
	fi
	test "$$(git -C $(FREEFALL) rev-parse HEAD)" = "$(REV)"
	@if ! git -C $(FREEFALL) apply --reverse --check --quiet "$(CURDIR)/native/observation.patch"; then \
		git -C $(FREEFALL) apply --reverse --check --quiet "$(CURDIR)/native/freefall.patch" || \
			git -C $(FREEFALL) apply "$(CURDIR)/native/freefall.patch" || exit 1; \
		git -C $(FREEFALL) apply "$(CURDIR)/native/observation.patch"; \
	fi
	cp $(NATIVE_SOURCES) $(FREEFALL)/app/Sources/FreefallClient/
	swift build --package-path $(FREEFALL)/app --product freefall-client -c debug

doctor: client
	$(CLIENT) doctor

pointer-test: client
	cp tests/PointerTests.swift $(FREEFALL)/app/Tests/FreefallClientTests/
	sh $(FREEFALL)/app/scripts/test.sh --build-system native --filter PointerTests

check: setup test demo pointer-test
	$(PY) -m tests.native_check
