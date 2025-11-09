# Use the official Python image from the Docker Hub
FROM python:3.10.12-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .
RUN pip install uv
RUN uv pip install --system -r requirements.txt

# Copy source
COPY . .

# Run the Discord bot
CMD ["python", "main.py"]
