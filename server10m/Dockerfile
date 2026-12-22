FROM node:22-bookworm-slim
WORKDIR /app
ENV NODE_ENV=production HOST=0.0.0.0 PORT=10000 LUMINA_MODEL_DIR=/app/live
COPY --chown=node:node server.js model-worker.js live-engine.js ./
# Export a verified immutable checkpoint into live/ before build.
COPY --chown=node:node live ./live
USER node
EXPOSE 10000
CMD ["node","server.js"]
