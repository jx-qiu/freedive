# Only the optional Mac app adapter needs the Freefall checkout.
PY = .venv/bin/python
FREEFALL = .build/freefall
REV = e369e3ecf6733df6e6de389d2050f487c8f361cf
CLIENT = $(FREEFALL)/app/.build/debug/freefall-client

-include local.mk
export SKYDIVE_BASE_URL SKYDIVE_MODEL

.PHONY: demo setup test live client doctor check
demo: setup
	$(PY) -m agent --offline --budget 160

live: setup
	$(PY) -m agent

setup: .venv/.installed .build/fixture

.venv/.installed: requirements.txt
	test -x $(PY) || uv venv --python 3.13 .venv
	uv pip install --python $(PY) -r requirements.txt
	touch $@

.build/fixture: native/Fixture.swift
	mkdir -p .build
	swiftc -module-cache-path .build/fixture-cache $< -o $@

test: .venv/.installed
	$(PY) -m unittest discover -s tests -v

client: $(CLIENT)

$(CLIENT): native/freefall.patch Makefile
	mkdir -p .build
	@if ! test -d $(FREEFALL)/.git; then \
		git clone --filter=blob:none --no-checkout https://github.com/walidboulanouar/freefall.git $(FREEFALL) && \
		git -C $(FREEFALL) sparse-checkout set app && \
		git -C $(FREEFALL) checkout --detach $(REV); \
	fi
	test "$$(git -C $(FREEFALL) rev-parse HEAD)" = "$(REV)"
	git -C $(FREEFALL) apply --reverse --check --quiet "$(CURDIR)/native/freefall.patch" || \
		git -C $(FREEFALL) apply "$(CURDIR)/native/freefall.patch"
	swift build --package-path $(FREEFALL)/app --product freefall-client -c debug

doctor: client
	$(CLIENT) doctor

check: setup client test
	$(PY) -m tests.native_check
	$(PY) -m agent --offline --budget 160 --hold 0
