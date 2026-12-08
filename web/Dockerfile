FROM node:22-alpine AS build
WORKDIR /app
COPY web/package.json ./
RUN npm install
COPY web/ .
RUN npm run build
FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY web/default.conf.template /etc/nginx/templates/default.conf.template
ENV PORT=8501
ENV BACKEND_URL=http://backend.railway.internal:8000
EXPOSE 8501

ENV NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1
