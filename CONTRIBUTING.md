# Contributing

## Development workflow

1. Fork the repository and create a branch from `master`.
2. Follow the setup instructions in [README.md](README.md).
3. Make focused changes and include tests for bug fixes and new behavior.
4. Run all checks before submitting:

   ```bash
   pytest
   ruff check .
   ruff format --check .
   ```

5. Commit your changes and open a pull request against `master`. Describe the change, its motivation, and how you verified it.

Use `ruff format .` to format Python files. Keep the public API compatible unless the change explicitly requires otherwise.

## Reporting issues

Include the Python version, operating system, commands run, complete error output, and a minimal reproduction when reporting a bug. Use the feature request template for enhancements.
