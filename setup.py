"""Include the repository's canonical VAE recipe in installed wheels."""
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.egg_info import egg_info


MODULES = {
    "octvideo": {"api", "cli_reconstruct", "cli_represent"},
    "octvideo.modules": {"dense_token_residual", "precision", "utils"},
    "octvideo.representations": {"sparse_video", "static_builder", "volumetric_octree"},
    "octvideo.representations.topdown": {"builder", "grad12", "grad12_triton", "static_triton"},
    "VAE": {"clip_io", "config", "decoder", "encoder", "inference", "losses", "model",
            "pretrained", "resampler", "stage_timing"},
}


class InferenceSources(egg_info):
    def find_sources(self):
        super().find_sources()
        # An old SOURCES.txt or a VCS plugin can add checkout-only files to the sdist.
        files = {"setup.py", "setup.cfg", "pyproject.toml", "MANIFEST.in", "README-PyPI.md",
                 "README.md", "configs/vae/k400.json"}
        for package, modules in MODULES.items():
            files.update(f"{package.replace('.', '/')}/{m}.py" for m in modules | {"__init__"})
        self.filelist.files[:] = [
            f for f in self.filelist.files
            if Path(f).as_posix() in files or Path(f).parts[0].endswith(".egg-info")
            or (len(Path(f).parts) == 1 and Path(f).name.startswith(("LICENSE", "NOTICE", "COPYING")))
        ]
        (Path(self.egg_info) / "SOURCES.txt").write_text(
            "\n".join(Path(f).as_posix() for f in self.filelist.files) + "\n", encoding="utf-8")


class BuildWithRecipe(build_py):
    def find_package_modules(self, package, package_dir):
        return [item for item in super().find_package_modules(package, package_dir)
                if item[1] == "__init__" or item[1] in MODULES[package]]

    def run(self):
        super().run()
        self.copy_file("configs/vae/k400.json", str(Path(self.build_lib) / "VAE/k400.json"))


setup(packages=list(MODULES), include_package_data=False,
      cmdclass={"build_py": BuildWithRecipe, "egg_info": InferenceSources})
