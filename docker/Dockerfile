# rsk container — actuarial/probabilistic risk on top of the hzrd platform.
#
# Layers rsk onto a pre-built hzrd image (which already carries the conda geo
# stack + editable hazard_platform), then installs rsk + its dashboard extra.
#
# Build (rebuild hzrd:latest FIRST so it has no stale L4 code):
#   docker build -t hzrd:latest -f ../hzrd/docker/Dockerfile ../hzrd
#   docker build --build-arg INSTALL_EXTRAS=dashboard -t rsk:latest -f docker/Dockerfile .
#
# Run:
#   docker run --rm -v hzrd-cache:/cache -v hzrd-out:/out rsk:latest run --state RI --days 365
#   docker run --rm -p 8050:8050 -v hzrd-out:/out rsk:latest serve --data-dir /out/RI
ARG HZRD_IMAGE=hzrd:latest
FROM ${HZRD_IMAGE}

USER root
ARG APP_HOME=/rsk
WORKDIR ${APP_HOME}

COPY --chown=$MAMBA_USER:$MAMBA_USER pyproject.toml ${APP_HOME}/pyproject.toml
COPY --chown=$MAMBA_USER:$MAMBA_USER README.md ${APP_HOME}/README.md
COPY --chown=$MAMBA_USER:$MAMBA_USER src ${APP_HOME}/src
COPY --chown=$MAMBA_USER:$MAMBA_USER configs ${APP_HOME}/configs
COPY --chown=$MAMBA_USER:$MAMBA_USER --chmod=755 docker/entrypoint.sh ${APP_HOME}/entrypoint.sh

# rsk imports the already-installed editable hazard_platform, so --no-deps keeps
# the base image's numpy/pandas/geopandas intact. INSTALL_EXTRAS adds e.g.
# "dashboard" (Dash) or "sim-power,market".
ARG MAMBA_DOCKERFILE_ACTIVATE=1
ARG INSTALL_EXTRAS=""
RUN pip install --no-deps -e . \
    && if [ -n "$INSTALL_EXTRAS" ]; then pip install -e ".[$INSTALL_EXTRAS]"; fi

USER $MAMBA_USER
ENTRYPOINT ["/rsk/entrypoint.sh"]
CMD ["run", "--state", "RI", "--days", "365"]
