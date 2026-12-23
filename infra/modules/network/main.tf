variable "name" { type = string }
variable "region" { type = string }
resource "google_compute_network" "this" {
  name                    = var.name
  auto_create_subnetworks = false
}
resource "google_compute_subnetwork" "this" {
  name                     = var.name
  region                   = var.region
  network                  = google_compute_network.this.id
  ip_cidr_range            = "10.20.0.0/24"
  private_ip_google_access = true
}
resource "google_compute_router" "this" {
  name    = var.name
  region  = var.region
  network = google_compute_network.this.id
}
resource "google_compute_router_nat" "this" {
  name                               = var.name
  router                             = google_compute_router.this.name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"
}
# The machine has no public address. People reach it through Identity-Aware Proxy only.
resource "google_compute_firewall" "iap" {
  name          = "${var.name}-iap"
  network       = google_compute_network.this.id
  source_ranges = ["35.235.240.0/20"]
  target_tags   = ["pitchstate"]
  allow {
    protocol = "tcp"
    ports    = ["22", "3100", "3101", "8100"]
  }
}
output "subnetwork" { value = google_compute_subnetwork.this.id }
