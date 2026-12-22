FROM node:22-bookworm-slim
WORKDIR /app
ENV NODE_ENV=production HOST=0.0.0.0 PORT=10000 LUMINA_MODEL_DIR=/app/live
ENV LUMINA_MANIFEST_SHA256=3aaec33fcc8c100009980b4515b2044c1426468e25db8f1e1d7b5d844320c7a7 LUMINA_WEIGHTS_SHA256=efc8838c876c380999a34ca2bfb74dbcd587029eb2cb3578578800c85440075c
COPY --chown=node:node server.js model-worker.js live-engine.js ./
# Export a verified immutable checkpoint into live/ before build.
COPY --chown=node:node live ./live
USER node
EXPOSE 10000
CMD ["node","server.js"]
