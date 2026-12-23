# One match-reading machine with a graphics card, private by default. Nothing here has been applied.
terraform {
  required_version = ">= 1.9"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
  }
}
variable "project" { type = string }
variable "region" {
  type    = string
  default = "asia-south1"
}
variable "zone" {
  type    = string
  default = "asia-south1-b"
}
variable "boot_image" { type = string }
provider "google" {
  project = var.project
  region  = var.region
}
module "network" {
  source = "../../modules/network"
  name   = "pitchstate"
  region = var.region
}
module "storage" {
  source  = "../../modules/storage"
  project = var.project
  name    = "pitchstate"
  region  = var.region
}
module "runner" {
  source     = "../../modules/runner"
  project    = var.project
  name       = "pitchstate"
  region     = var.region
  zone       = var.zone
  subnetwork = module.network.subnetwork
  bucket     = module.storage.bucket
  images     = module.storage.images
  boot_image = var.boot_image
}
