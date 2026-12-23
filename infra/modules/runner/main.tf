variable "project" { type = string }
variable "name" { type = string }
variable "region" { type = string }
variable "zone" { type = string }
variable "subnetwork" { type = string }
variable "bucket" { type = string }
variable "images" { type = string }
variable "machine_type" {
  type    = string
  default = "g2-standard-8"
}
variable "boot_image" {
  type        = string
  description = "An image with the NVIDIA driver, Docker and the container toolkit already installed"
}
resource "google_service_account" "runner" {
  project      = var.project
  account_id   = "${var.name}-runner"
  display_name = "Pitchstate runner"
}
resource "google_storage_bucket_iam_member" "matches" {
  bucket = var.bucket
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.runner.email}"
}
resource "google_artifact_registry_repository_iam_member" "pull" {
  project    = var.project
  location   = var.region
  repository = var.images
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.runner.email}"
}
resource "google_project_iam_member" "write" {
  for_each = toset(["roles/logging.logWriter", "roles/monitoring.metricWriter"])
  project  = var.project
  role     = each.value
  member   = "serviceAccount:${google_service_account.runner.email}"
}
resource "google_compute_instance" "runner" {
  project      = var.project
  name         = "${var.name}-runner"
  zone         = var.zone
  machine_type = var.machine_type
  tags         = ["pitchstate"]
  boot_disk {
    initialize_params {
      image = var.boot_image
      size  = 100
      type  = "pd-balanced"
    }
  }
  network_interface { subnetwork = var.subnetwork }
  scheduling {
    on_host_maintenance = "TERMINATE"
    automatic_restart   = true
  }
  shielded_instance_config {
    enable_secure_boot          = false # the NVIDIA driver module is not signed for secure boot
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }
  metadata = { enable-oslogin = "TRUE" }
  service_account {
    email  = google_service_account.runner.email
    scopes = ["cloud-platform"]
  }
}
output "instance" { value = google_compute_instance.runner.name }
