#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>

// ===== WIFI =====
const char* ssid = "OPPOK13";
const char* password = "SLR@1982";

// ===== SERVER =====
const char* serverUrl = "http://192.168.29.71:5000/upload";

// ===== PINS =====
#define PIR_PIN 13
#define FLASH_LED 4

// ===== CAMERA MODEL =====
#define CAMERA_MODEL_AI_THINKER

// ===== CAMERA PINS =====
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ===== WIFI CONNECT FUNCTION =====
void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  Serial.print("Connecting to WiFi");

  int retry = 0;
  while (WiFi.status() != WL_CONNECTED && retry < 20) {
    delay(500);
    Serial.print(".");
    retry++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi Connected!");
    Serial.print("ESP IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nWiFi FAILED!");
    Serial.print("Status Code: ");
    Serial.println(WiFi.status());
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(PIR_PIN, INPUT_PULLDOWN);
  pinMode(FLASH_LED, OUTPUT);

  // ===== CAMERA CONFIG =====
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;

  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 10;
  config.fb_count = 1;

  // ===== INIT CAMERA =====
  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("Camera init failed");
    return;
  }

  // ===== CONNECT WIFI =====
  connectWiFi();
}

// ===== LOOP =====
void loop() {

  // Auto-reconnect WiFi
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Reconnecting WiFi...");
    WiFi.disconnect();
    connectWiFi();
  }

  if (digitalRead(PIR_PIN) == HIGH) {

    Serial.println("Motion Detected!");

    digitalWrite(FLASH_LED, HIGH);
    delay(200);

    camera_fb_t * fb = esp_camera_fb_get();

    if (!fb) {
      Serial.println("Capture failed");
      digitalWrite(FLASH_LED, LOW);
      return;
    }

    if (WiFi.status() == WL_CONNECTED) {

      HTTPClient http;
      http.begin(serverUrl);
      http.addHeader("Content-Type", "image/jpeg");

      int response = http.POST(fb->buf, fb->len);

      Serial.print("Server Response: ");
      Serial.println(response);

      http.end();
    } else {
      Serial.println("WiFi not connected");
    }

    esp_camera_fb_return(fb);

    digitalWrite(FLASH_LED, LOW);

    delay(5000); // avoid repeated triggers
  }

  delay(200);
}