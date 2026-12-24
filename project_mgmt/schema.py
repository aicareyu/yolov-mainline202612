"""Versioned project file schema. Paths inside a project are relative."""

SCHEMA_VERSION = "1.0"
APPLICATION_VERSION = "mainline-1"
PROJECT_FILE = "project.aieproj"
RECIPE_FILE = "recipe.json"
LIST_FILE = "project_list.json"
LOCK_FILE = ".lock"

NAME_MIN = 3
NAME_MAX = 40

REQUIRED_PROJECT_FIELDS = (
    "schemaVersion",
    "projectId",
    "name",
    "description",
    "created",
    "modified",
    "applicationVersion",
    "projectVersion",
    "activeRecipe",
    "tools",
    "models",
    "datasets",
    "settings",
)
