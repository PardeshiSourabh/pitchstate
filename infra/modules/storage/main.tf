variable "project" { type = string }
variable "name" { type = string }
variable "region" { type = string }
variable "keep_days" {
  type        = number
  default     = 365
  description = "Days before match data moves to cheaper storage"
}
resource "google_storage_bucket" "matches" {
  project                     = var.project
  name                        = "${var.project}-${var.name}-matches"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false
  versioning { enabled = true }
  lifecycle_rule {
    condition { age = var.keep_days }
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }
}
resource "google_artifact_registry_repository" "images" {
  project       = var.project
  location      = var.region
  repository_id = var.name
  format        = "DOCKER"
}
output "bucket" { value = google_storage_bucket.matches.name }
output "images" { value = google_artifact_registry_repository.images.name }
