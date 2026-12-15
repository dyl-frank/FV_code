"""Readable unittest output shared by the unit-test entry points."""
import unittest


class CompactTestResult(unittest.TextTestResult):
    def getDescription(self, test):
        return ".".join(test.id().split(".")[-2:])

    def _exc_info_to_string(self, err, test):
        # Retain useful numerical diagnostics without stack frames or full
        # NumPy array dumps. Failed tests and unexpected errors still fail.
        exception_type, exception, _ = err
        lines = [line.strip() for line in str(exception).splitlines() if line.strip()]
        if issubclass(exception_type, AssertionError):
            summary = []
            for line in lines:
                if line.startswith(("ACTUAL:", "DESIRED:")):
                    break
                if not line.startswith("Not equal to tolerance"):
                    summary.append(line)
            return "; ".join(summary) or "Assertion failed"
        return f"{exception_type.__name__}: {' '.join(lines)}"

    def printErrors(self):
        if self.failures or self.errors:
            self.stream.writeln("\nFailure details:")
        for label, entries in (("FAIL", self.failures), ("ERROR", self.errors)):
            for test, message in entries:
                self.stream.writeln(f"  {label} {self.getDescription(test)}")
                self.stream.writeln(f"    {message}")


class CompactTestRunner(unittest.TextTestRunner):
    resultclass = CompactTestResult
