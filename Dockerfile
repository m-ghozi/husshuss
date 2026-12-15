FROM nginx/nginx-unprivileged:stable-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html web.css web.js dabs.py /usr/share/nginx/html/
COPY sounds/huss*.wav /usr/share/nginx/html/sounds/

EXPOSE 8080
